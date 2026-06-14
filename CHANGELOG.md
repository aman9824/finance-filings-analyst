# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is
[SemVer](https://semver.org/).

## [0.1.0] - 2026-06-14

### Added
- **Ingestion** with offset-stable normalization (CRLF + HTML → text) and section-aware,
  overlapping chunking (`ingest/`).
- **Hybrid retrieval**: BM25 (lexical) + in-memory cosine (dense) fused with Reciprocal
  Rank Fusion (`retrieval/`).
- **Grounded extraction** behind an `LLMProvider` strategy with a cite-or-abstain prompt and
  forced tool-use schema (`extract/`, `providers/`).
- **Citation verifier** — the trust core: verbatim-span resolution (exact + whitespace
  -tolerant) and value-in-quote checks; offset-precise section attribution; unverifiable
  findings are rejected, never surfaced as data (`citations/verifier.py`).
- **Providers**: deterministic `MockProvider` (fixture + heuristic) and `VertexProvider`
  (Claude on Vertex AI via Anthropic SDK, forced tool-use, retries/timeouts).
- **Embedders**: deterministic hashing-trick `MockEmbedder` and `VertexEmbedder`
  (Vertex text embeddings).
- **Report** model + JSON and Markdown renderers with verification stats (`report/`).
- **CLI** (Typer, UTF-8 safe) and **FastAPI** service exposing the same pipeline.
- **Eval suite**: gold-labelled cases, scorecard (numeric accuracy, risk recall, citation
  validity, hallucination rate), and a CI-gating runner (`evals/`).
- Typed config (pydantic-settings), structured logging (structlog), full test suite,
  GitHub Actions CI (Py 3.11/3.12), Dockerfile, Makefile.

### Verified
- Smoke-tested against **live Vertex AI** (Claude Opus 4.8): all KPIs/risks extracted and
  100% citation-verified, 0 hallucinations. Docker image built + run via Podman.

### Fixed
- Vertex region split: Claude Opus 4.x is served only on the **`global`** endpoint
  (`vertex_region` now defaults to `global`); text-embedding models are **regional**
  (new `vertex_embed_region`, default `us-central1`).
- `VertexProvider` retries now fire only on transient errors (timeouts / 429 / 5xx),
  never on permanent 4xx like a bad request.

### Notes
- Default provider is `mock` — the full pipeline runs offline with zero credentials.
- Bundled sample filing is synthetic; figures are invented for deterministic demo/eval.
