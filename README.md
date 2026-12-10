# Related Work Generator with a Judge LLM

Local research assistant for scholarly paper search, relevance ranking, and BibTeX retrieval. The current product flow is the retrieval/BibTeX workflow; it does not generate a prose related-work section.

## Current flow

```text
Streamlit UI (app.py)
  -> POST /runs and poll GET /runs/{id}
FastAPI (api.py)
  -> record a job in SQLite
  -> run the retrieval workflow in run.py
  -> start Scholar MCP server as a subprocess
  -> search, expand references, rank/filter papers, retrieve BibTeX
  -> save report.md, references.bib, papers.json
```

The API uses SQLite and a process-local background task. An API restart marks an in-flight run failed; submit it again after the service is healthy. The hourly rate limit is per process.

## Run locally

Requires Python 3.12+, `uv`, and model provider credentials.

```powershell
uv sync
$env:WRITER_MODEL = "openai:gpt-6.1-terra"
$env:NOTES_MODEL = "openai:gpt-5.6-luna"
uv run uvicorn api:app --reload
```

The API listens on `http://localhost:8000`. OpenAPI docs are at `/docs`. In development, requests are open if `API_TOKEN` is unset. Set `API_TOKEN` to require `Authorization: Bearer <token>`. Production mode rejects requests when the token is missing.

Submit and inspect a run:

```powershell
curl.exe -X POST http://localhost:8000/runs `
  -H "Content-Type: application/json" `
  -H "Authorization: Bearer $env:API_TOKEN" `
  -d '{"topic":"named entity recognition for low-resource languages"}'
curl.exe http://localhost:8000/runs/<run-id> -H "Authorization: Bearer $env:API_TOKEN"
```

Start the UI in a second terminal:

```powershell
$env:API_URL = "http://localhost:8000"
uv run streamlit run app.py
```

## Local containers

Copy `.env.example` to a private `.env` file and fill in `API_TOKEN`, `WRITER_MODEL`, and provider credentials. `.env` is excluded from Git and the Docker build context. Then:

```powershell
docker compose up --build
```

The UI is at `http://localhost:8501`; the API is bound to localhost at `http://localhost:8000`. Compose uses persistent local volumes for job records and outputs. `RUNS_ENABLED=false` disables new submissions as a kill switch. `MAX_ACTIVE_RUNS` and `MAX_RUNS_PER_HOUR` configure basic admission controls.

## AWS and cost

The paid AWS deployment template and deploy script have been removed. The previous design created an ALB and Fargate services, and also used ECR, S3, DynamoDB, and Secrets Manager. These can incur charges, so this repository no longer provisions them.

For a strict $0 target, run the application with Docker Compose on your own computer. An EC2 setup may fit an active Free Tier allowance, but eligibility and account age matter; check the Billing console before launching anything. The step-by-step, single-instance guide is [EC2_DEPLOYMENT.md](EC2_DEPLOYMENT.md). [AWS Free Tier plans](https://docs.aws.amazon.com/us_en/awsaccountbilling/latest/aboutv2/free-tier-plans.html) · [EC2 Free Tier usage](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-free-tier-usage.html)

The API uses local SQLite and local output files only. AWS storage integrations were removed. The EC2 guide avoids an ALB, Fargate, ECR, S3, DynamoDB, and Secrets Manager; it is not a guarantee of zero cost. Model-provider API usage is separate from AWS and may still cost money.

## Implemented and remaining

- **API:** `POST /runs` starts a background run; `GET /runs/{id}` returns status, metrics, errors, and available artifacts. Completed files can be downloaded at `/runs/{id}/files/{filename}`.
- **UI:** topic form, status polling, result metrics, and downloads for the files actually produced (`report.md`, `references.bib`, and `papers.json`).
- **Container:** `uv` Docker image and local Docker Compose for API and UI.
- **Safety controls:** optional bearer token, production token requirement, topic length limit, per-client hourly request cap, active-run cap, and a run-submission kill switch.
- **AWS deployment:** the paid ECS/Fargate stack was removed at the user's request. No AWS resources have been created. The replacement is a documented EC2 + Docker Compose option that must be checked against the account's Free Tier eligibility.
- **Remaining safety work:** a shared per-user rate limiter and hard per-run token budget. Current workflow iteration limits remain in code.
- **Portfolio:** add an architecture diagram, measured evaluation results, representative output files, demo video, and resume line after deployment is repeatable.

