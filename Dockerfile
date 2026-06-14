# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    FA_LLM_PROVIDER=mock \
    FA_EMBEDDER=mock

WORKDIR /app

# Install dependencies first (better layer caching).
COPY pyproject.toml README.md LICENSE CHANGELOG.md ./
COPY src ./src
RUN pip install --upgrade pip && pip install -e .

# App data + evals (needed for `make demo` / eval inside the container).
COPY data ./data
COPY evals ./evals

# Default: run the offline demo. Override the command to serve the API:
#   docker run -p 8000:8000 filings-analyst \
#     python -m uvicorn filings_analyst.api:app --host 0.0.0.0 --port 8000
ENTRYPOINT ["python", "-m", "filings_analyst.cli"]
CMD ["analyze", "data/samples/acme_robotics_10k.txt"]
