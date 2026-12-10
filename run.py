"""Run the grounded related-work generation agent."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from agent.graph import _normalize_gold_items, build_graph, initial_state

logger = logging.getLogger(__name__)


def create_retrieval_models() -> tuple[Any, Any]:
    """Create only the query planner and relevance scorer needed for retrieval."""
    load_dotenv()
    writer_name = os.getenv("WRITER_MODEL")
    notes_name = os.getenv("NOTES_MODEL", "openai:gpt-5-nano")
    if not writer_name:
        raise RuntimeError("Set WRITER_MODEL, for example openai:gpt-4.1-mini")
    return init_chat_model(writer_name), init_chat_model(notes_name)


async def run_with_mcp(topic: str, output_root: str | Path = "outputs",
                       writer: Any | None = None, judge: Any | None = None,
                       notes_model: Any | None = None,
                       keep_unresolved: bool = False,
                       gold: str | Path | None = None) -> dict[str, Any]:
    """Retrieve and rank papers in one persistent MCP stdio session."""
    gold_items = None
    if gold:
        gold_items = _normalize_gold_items(json.loads(Path(gold).read_text(encoding="utf-8")))
    if writer is None or notes_model is None:
        configured_writer, configured_notes = create_retrieval_models()
        writer = writer or configured_writer
        notes_model = notes_model or configured_notes
    # The retrieval workflow does not draft, judge, or compose paper claims.
    judge = judge or writer
    client = MultiServerMCPClient({
        "scholar": {
            "command": "uv",
            "args": ["run", "python", "scholar_server.py"],
            "env": {"UV_CACHE_DIR": os.environ.get(
                "UV_CACHE_DIR", str(Path(os.environ.get("TEMP", ".")) / "uv-cache-related-work"))},
            "transport": "stdio",
        }
    })
    async with client.session("scholar") as session:
        tools = await load_mcp_tools(session)
        graph = build_graph(writer=writer, judge=judge, tools=tools, output_root=output_root,
                            notes_model=notes_model, keep_unresolved=keep_unresolved,
                            retrieval_only=True)
        return await graph.ainvoke(initial_state(topic, output_root, gold=gold_items))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieve and relevance-rank scholarly papers.")
    parser.add_argument("topic", help="Research topic or idea")
    parser.add_argument("--out", default="outputs", help="Output directory root (default: outputs)")
    parser.add_argument("--keep-unresolved", action="store_true",
                        help="Keep unresolved sentences in TeX prefixed with %% UNVERIFIED")
    parser.add_argument("--gold", default=None,
                        help="JSON list of gold titles (strings or {title, aliases}) for the recall table")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = asyncio.run(run_with_mcp(args.topic, args.out,
                                          keep_unresolved=args.keep_unresolved,
                                          gold=args.gold))
    except Exception:
        logger.exception("Related-work generation failed")
        return 1
    logger.info("Finished: %s", result.get("output_dir", args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
