"""End-to-end pipeline: ingest → chunk → retrieve → extract → verify → report.

This is the one function the CLI, the API, and the eval harness all call. Providers and
the embedder are injected (built from settings via the factory) so the same pipeline runs
identically against the mock or the real Vertex backend.
"""

from __future__ import annotations

from filings_analyst.citations.verifier import verify
from filings_analyst.config import Settings, get_settings
from filings_analyst.embeddings.base import Embedder
from filings_analyst.extract.extractor import run_extraction
from filings_analyst.extract.targets import DEFAULT_KPI_SPECS
from filings_analyst.factory import build_embedder, build_provider
from filings_analyst.ingest.chunker import chunk_document
from filings_analyst.ingest.loader import Document, load_file, load_text
from filings_analyst.logging import get_logger
from filings_analyst.models import KPISpec, Report
from filings_analyst.providers.base import LLMProvider
from filings_analyst.report.builder import build_report
from filings_analyst.retrieval.hybrid import HybridRetriever

log = get_logger(__name__)


def analyze(
    doc: Document,
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    embedder: Embedder | None = None,
    kpi_specs: list[KPISpec] | None = None,
    max_risks: int = 5,
) -> Report:
    """Run the full analysis on an already-loaded document."""
    settings = settings or get_settings()
    provider = provider or build_provider(settings)
    embedder = embedder or build_embedder(settings)
    kpi_specs = kpi_specs or DEFAULT_KPI_SPECS

    chunks = chunk_document(doc, size=settings.chunk_size, overlap=settings.chunk_overlap)
    retriever = HybridRetriever(chunks, embedder)
    log.info("pipeline.start", document=doc.name, chunks=len(chunks), provider=provider.name)

    result = run_extraction(
        doc,
        retriever,
        provider,
        kpi_specs,
        max_risks=max_risks,
        top_k=settings.top_k,
        bm25_weight=settings.bm25_weight,
    )
    verified = verify(result, doc, chunks, {s.key: s.label for s in kpi_specs})
    report = build_report(doc, result, verified, kpi_specs, provider.name)
    log.info(
        "pipeline.done",
        document=doc.name,
        verified=report.stats.verified,
        rejected=report.stats.rejected,
        citation_validity=report.stats.citation_validity,
    )
    return report


def analyze_file(path: str, **kwargs: object) -> Report:
    return analyze(load_file(path), **kwargs)  # type: ignore[arg-type]


def analyze_text(text: str, name: str = "input", **kwargs: object) -> Report:
    return analyze(load_text(text, name=name), **kwargs)  # type: ignore[arg-type]
