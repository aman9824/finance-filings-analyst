.PHONY: install test lint typecheck check demo run eval api docker clean

PY ?= python
SAMPLE ?= data/samples/acme_robotics_10k.txt

install:          ## Install package + dev dependencies
	$(PY) -m pip install -e ".[dev]"

install-vertex:   ## Install the optional real Vertex AI backend
	$(PY) -m pip install -e ".[dev,vertex]"

test:             ## Run the test suite
	$(PY) -m pytest

lint:             ## Lint with ruff
	$(PY) -m ruff check .

typecheck:        ## Type-check with mypy (strict)
	$(PY) -m mypy

check: lint typecheck test eval  ## Everything CI runs

demo:             ## Analyze the bundled sample with the offline mock provider
	$(PY) -m filings_analyst.cli analyze $(SAMPLE)

run:              ## Analyze your own filing: make run FILE=path/to/filing.txt
	$(PY) -m filings_analyst.cli analyze $(FILE)

eval:             ## Run the eval suite and gate on thresholds
	$(PY) -m evals.run_evals

api:              ## Serve the HTTP API on :8000
	$(PY) -m uvicorn filings_analyst.api:app --host 0.0.0.0 --port 8000

docker:           ## Build the Docker image
	docker build -t filings-analyst .

clean:            ## Remove caches and build artifacts
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info out
