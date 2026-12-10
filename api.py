"""HTTP API for long-running scholarly retrieval jobs."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import sqlite3
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from run import run_with_mcp

load_dotenv()
logger = logging.getLogger(__name__)
OUTPUT_ROOT = Path(os.getenv("OUTPUT_ROOT", "outputs")).resolve()
DB_PATH = Path(os.getenv("JOB_DB_PATH", "data/jobs.sqlite3")).resolve()
MAX_ACTIVE_RUNS = max(1, int(os.getenv("MAX_ACTIVE_RUNS", "1")))
MAX_RUNS_PER_HOUR = max(1, int(os.getenv("MAX_RUNS_PER_HOUR", "3")))
MAX_TOPIC_CHARS = max(100, int(os.getenv("MAX_TOPIC_CHARS", "1000")))
RATE_EVENTS: dict[str, deque[float]] = defaultdict(deque)
JOB_TASKS: dict[str, asyncio.Task[None]] = {}


class RunRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=MAX_TOPIC_CHARS)

    @field_validator("topic")
    @classmethod
    def strip_topic(cls, value: str) -> str:
        topic = value.strip()
        if len(topic) < 3:
            raise ValueError("Topic must contain at least three non-space characters")
        return topic


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("""CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY, topic TEXT NOT NULL, status TEXT NOT NULL,
        created_at REAL NOT NULL, updated_at REAL NOT NULL,
        output_dir TEXT, result_json TEXT, error TEXT
    )""")
    return connection


def _update_job(job_id: str, status: str, **fields: Any) -> None:
    with _connection() as connection:
        if status == "running":
            connection.execute("UPDATE jobs SET status=?, updated_at=? WHERE id=?",
                               (status, time.time(), job_id))
        else:
            output_dir = fields.get("output_dir")
            result_json = fields.get("result_json")
            error = fields.get("error")
            connection.execute(
                "UPDATE jobs SET status=?, updated_at=?, output_dir=COALESCE(?, output_dir), "
                "result_json=COALESCE(?, result_json), error=COALESCE(?, error) WHERE id=?",
                (status, time.time(), output_dir, result_json, error, job_id))


def _store_artifacts(output_dir: Path) -> list[str]:
    return [name for name in ("report.md", "references.bib", "papers.json")
            if (output_dir / name).is_file()]


@contextmanager
def _connection():
    connection = _connect()
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _api_auth(authorization: str | None = Header(default=None)) -> str:
    expected = os.getenv("API_TOKEN", "")
    if os.getenv("ENVIRONMENT", "development").casefold() == "production" and not expected:
        raise HTTPException(status_code=503, detail="API_TOKEN must be configured in production")
    if expected:
        supplied = authorization.removeprefix("Bearer ") if authorization else ""
        if not hmac.compare_digest(supplied, expected):
            raise HTTPException(status_code=401, detail="Invalid or missing API token")
    return "authenticated"


def _limit_submitter(request: Request) -> str:
    identity = request.client.host if request.client else "unknown"
    now = time.monotonic()
    events = RATE_EVENTS[identity]
    while events and now - events[0] > 3600:
        events.popleft()
    if len(events) >= MAX_RUNS_PER_HOUR:
        raise HTTPException(status_code=429, detail="Hourly run limit reached")
    events.append(now)
    return identity


def _active_count(connection: sqlite3.Connection) -> int:
    return int(connection.execute(
        "SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running')"
    ).fetchone()[0])


async def _execute_job(job_id: str, topic: str) -> None:
    _update_job(job_id, "running")
    try:
        result = await run_with_mcp(topic, output_root=OUTPUT_ROOT)
        output_dir = Path(str(result.get("output_dir", ""))).resolve()
        if not output_dir.is_relative_to(OUTPUT_ROOT):
            raise RuntimeError("Workflow returned an output path outside OUTPUT_ROOT")
        safe_result = {key: value for key, value in result.items() if key != "retrieved_papers"}
        files = _store_artifacts(output_dir)
        safe_result["files"] = files
        _update_job(job_id, "succeeded", output_dir=str(output_dir),
                    result_json=json.dumps(safe_result, default=str))
    except asyncio.CancelledError:
        _update_job(job_id, "cancelled")
        raise
    except Exception as exc:
        logger.exception("Run %s failed", job_id)
        _update_job(job_id, "failed", error=str(exc)[:1000])
    finally:
        JOB_TASKS.pop(job_id, None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with _connection() as connection:
        connection.execute(
            "UPDATE jobs SET status='failed', updated_at=?, error='Service restarted before the run completed' "
            "WHERE status IN ('queued', 'running')", (time.time(),))
    yield


app = FastAPI(title="Related Work Generator API", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs", status_code=202, dependencies=[Depends(_api_auth)])
async def create_run(payload: RunRequest, request: Request) -> dict[str, Any]:
    if os.getenv("RUNS_ENABLED", "true").casefold() in {"0", "false", "no"}:
        raise HTTPException(status_code=503, detail="New runs are temporarily disabled")
    job_id = uuid.uuid4().hex
    now = time.time()
    if len(JOB_TASKS) >= MAX_ACTIVE_RUNS:
        raise HTTPException(status_code=429, detail="Run capacity is full; retry later")
    _limit_submitter(request)
    with _connection() as connection:
        if _active_count(connection) >= MAX_ACTIVE_RUNS:
            raise HTTPException(status_code=429, detail="Run capacity is full; retry later")
        connection.execute("INSERT INTO jobs(id, topic, status, created_at, updated_at) VALUES (?, ?, 'queued', ?, ?)",
                           (job_id, payload.topic, now, now))
    JOB_TASKS[job_id] = asyncio.create_task(_execute_job(job_id, payload.topic))
    return {"id": job_id, "status": "queued", "status_url": f"/runs/{job_id}"}


def _job_payload(row: sqlite3.Row) -> dict[str, Any]:
    result = json.loads(row["result_json"]) if row["result_json"] else None
    files: list[str] = []
    job_id = row["id"]
    created_at, updated_at = row["created_at"], row["updated_at"]
    error = row["error"]
    topic, status = row["topic"], row["status"]
    if row["status"] == "succeeded" and row["output_dir"]:
        directory = Path(row["output_dir"])
        files = [name for name in ("report.md", "references.bib", "papers.json",
                                   "related_work.tex", "trace.json")
                 if (directory / name).is_file()]
    return {"id": job_id, "topic": topic, "status": status,
            "created_at": created_at, "updated_at": updated_at,
            "result": result, "error": error, "files": files}


@app.get("/runs/{job_id}", dependencies=[Depends(_api_auth)])
def get_run(job_id: str) -> dict[str, Any]:
    with _connection() as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return _job_payload(row)


@app.get("/runs/{job_id}/files/{filename}", dependencies=[Depends(_api_auth)])
def download_file(job_id: str, filename: str) -> Any:
    allowed = {"report.md", "references.bib", "papers.json", "related_work.tex", "trace.json"}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="File not found")
    with _connection() as connection:
        row = connection.execute("SELECT status, output_dir FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Run not found")
    if row["status"] != "succeeded":
        raise HTTPException(status_code=409, detail="Run has no completed output yet")
    if not row["output_dir"]:
        raise HTTPException(status_code=409, detail="Run has no completed output yet")
    directory = Path(row["output_dir"]).resolve()
    path = (directory / filename).resolve()
    if not directory.is_relative_to(OUTPUT_ROOT) or not path.is_relative_to(directory) or not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=filename)
