# AI Filings Analyst

> Extract KPIs & risk signals from SEC filings (10-K / 10-Q / earnings) with
> **machine-verified, span-level citations**. RAG-grounded, eval-gated, runs offline.

[![CI](https://github.com/aman9824/finance-filings-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/aman9824/finance-filings-analyst/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Paste a filing; get back structured financials and risks where **every figure is proven to
appear verbatim in the source**. Numbers the model can't cite are *rejected before they reach
the report* — so "no hallucinated numbers" is a guarantee enforced by code, not a hope.

```bash
make demo      # analyzes the bundled sample with zero credentials
```

---

## Why this exists

The thing that kills LLMs in finance is a confidently wrong number. This tool is built so
that **a figure cannot appear in the output unless its supporting quote is found verbatim in
the source filing, and the number itself is inside that quote.** Verification is a separate,
deterministic layer that re-checks the model — the model is never trusted to have cited
correctly; it is *checked*.

The whole pipeline runs offline against a deterministic mock provider (so reviewers and CI
need no API keys), and swaps to **Claude on Google Vertex AI** for real analysis by flipping
one environment variable.

---

## Architecture

```mermaid
flowchart TD
    A[Filing .txt/.htm] --> B[Ingest<br/>normalize + keep char offsets]
    B --> C[Chunk<br/>section-aware, exact spans]
    C --> D[Hybrid Retrieval<br/>BM25 + embeddings, RRF]
    D --> E[Extract<br/>LLMProvider: cite-or-abstain]
    E --> F[Citation Verifier<br/>verbatim span + value-in-quote]
    F -->|verified| G[Report<br/>JSON + Markdown]
    F -->|unverifiable| H[Rejected<br/>logged, never shown as data]

    subgraph Providers [injected, env-selected]
      P1[MockProvider<br/>deterministic, offline]
      P2[VertexProvider<br/>Claude on Vertex AI]
    end
    Providers -.-> E

    subgraph Eval [eval-gated in CI]
      V[Gold labels] --> W[Scorecard:<br/>accuracy, citation validity,<br/>hallucination rate]
    end
    G -.-> W
```

**Flow:** ingest (normalize once, record character offsets) → chunk (section-aware, exact
spans) → retrieve relevant chunks per target via **hybrid BM25 + dense fusion** → extract
KPIs/risks through the provider with a **cite-or-abstain** prompt → **verify every citation**
against the source → assemble a report. Offsets are carried end-to-end; that's what makes the
final citations checkable.

---

## Quickstart

```bash
make install          # editable install + dev tools (mock-only; no credentials)
make demo             # analyze the bundled ACME Robotics 10-K sample
make run FILE=my_filing.txt
make check            # lint + type-check + tests + eval gate (what CI runs)
```

Or use the CLI / API directly:

```bash
filings-analyst analyze data/samples/acme_robotics_10k.txt            # markdown
filings-analyst analyze filing.txt --format json --out report.json    # JSON
python -m uvicorn filings_analyst.api:app --port 8000                 # POST /analyze
```

### Example output (mock provider, bundled sample)

```text
| KPI              | Value            | Period | Section               | Source span  |
|------------------|------------------|--------|-----------------------|--------------|
| Total revenue    | $1,250.4 million | FY2024 | Item 7. MD&A          | [1610:1660]  |
| Net income       | $142.0 million   | FY2024 | Item 7. MD&A          | [1992:2021]  |
| Operating margin | 14.3%            | FY2024 | Item 7. MD&A          | [1931:1957]  |
...
Findings returned: 13 (verified 13, rejected 0, abstained 0)
Citation validity: 100%  ·  Hallucination rate: 0%
```

---

## Using real Claude (Vertex AI)

```bash
make install-vertex
gcloud auth application-default login          # ADC

export FA_LLM_PROVIDER=vertex
export FA_EMBEDDER=vertex                       # optional: real semantic embeddings
export FA_VERTEX_PROJECT_ID=your-gcp-project
export FA_VERTEX_REGION=global                  # Claude (Opus 4.x) is served on the global endpoint
export FA_VERTEX_EMBED_REGION=us-central1       # embedding models are regional, not global
export FA_LLM_MODEL=claude-opus-4-8

filings-analyst analyze filing.txt
```

> **Region note (verified against live Vertex):** Claude Opus 4.x is **only servable on the
> `global` endpoint** — a regional location returns `FAILED_PRECONDITION`. Vertex text
> -embedding models are the opposite: **regional** (e.g. `us-central1`), not on `global`.
> Hence the two separate region settings.

The model is forced to return its findings through a single `record_findings` tool call
(schema-valid JSON), and then **the same verifier** re-checks every quote — so the real
backend is held to exactly the trust bar the mock is.

---

## How it works

| Stage | Module | Notes |
|---|---|---|
| Ingest | `ingest/loader.py` | CRLF + HTML → text, normalized **once**; offsets index this canonical text |
| Chunk | `ingest/chunker.py` | Overlapping windows snapped to sentence boundaries; section labels via `ingest/sections.py` |
| Retrieve | `retrieval/{bm25,vector,hybrid}.py` | BM25 (lexical) + cosine (dense) fused with **Reciprocal Rank Fusion** |
| Extract | `extract/`, `providers/` | `LLMProvider` strategy; **cite-or-abstain** prompt + forced tool-use |
| **Verify** | `citations/verifier.py` | **The flourish.** Verbatim-span + value-in-quote checks; offset-precise section attribution |
| Report | `report/builder.py` | JSON + Markdown; stats: citation validity, hallucination rate |
| Eval | `evals/` | Gold-labelled cases → scorecard; **CI fails** below thresholds |

### Design choices worth calling out
- **Offset integrity is the backbone.** Normalize once, then never re-normalize — every
  span stays valid back to the source.
- **Verification is independent of the provider.** Mock and Claude both pass through the
  same checker, so the guarantee doesn't depend on which model ran.
- **Hybrid retrieval over pure vectors.** Filings reward exact-term matches (`net revenue`,
  `Item 1A`); BM25 + dense via RRF beats either alone and needs no score normalization.
- **Mock-first.** Default config runs the full pipeline deterministically with no network,
  so the demo, tests, and CI are free and reproducible.

---

## Limitations (read me)

- **Synthetic sample.** The bundled `acme_robotics_10k.txt` is fictional, for deterministic
  demo/eval. Point it at real filings for real analysis.
- **The mock provider is not AI.** It returns authored fixtures for the bundled sample and a
  simple keyword/number heuristic otherwise — enough to exercise retrieval + verification end
  to end, but real extraction quality requires the Vertex backend.
- **Verification is exactness, not understanding.** It proves a number was copied from the
  source; it does not check the number is the *right* KPI or that the filing itself is correct.
- **Tables.** Plain-text extraction handles prose and inline figures well; richly formatted
  HTML financial tables are flattened heuristically and may need a dedicated table parser.
- **Not investment advice.** Informational/educational tool.

---

## Development

```bash
make lint        # ruff
make typecheck   # mypy --strict
make test        # pytest
make eval        # eval gate
```

CI (GitHub Actions) runs lint + type-check + tests + the eval gate on Python 3.11 and 3.12.

## License

MIT — see [LICENSE](LICENSE).
