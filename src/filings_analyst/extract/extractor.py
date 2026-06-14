"""Extraction orchestration: retrieve grounding chunks, then call the provider once.

For each KPI we retrieve the chunks most relevant to that metric; we also run a single
risk-oriented query. The union of those chunks (deduped, relevance-ordered) is the
*grounding context* handed to the provider. Retrieving per-target keeps the context tight
and on-point; calling the provider once over the union keeps it a single (cheaper) round
-trip while still giving the model everything it needs.
"""

from __future__ import annotations

from filings_analyst.extract.targets import RISK_QUERY
from filings_analyst.ingest.loader import Document
from filings_analyst.logging import get_logger
from filings_analyst.models import Chunk, KPISpec
from filings_analyst.providers.base import ExtractionRequest, ExtractionResult, LLMProvider
from filings_analyst.retrieval.hybrid import HybridRetriever

log = get_logger(__name__)


def _gather_context(
    retriever: HybridRetriever,
    kpi_specs: list[KPISpec],
    max_risks: int,
    top_k: int,
    bm25_weight: float,
) -> list[Chunk]:
    """Union of per-target retrievals, preserving best-rank order and de-duplicating."""
    ordered: list[Chunk] = []
    seen: set[str] = set()

    queries = [f"{s.label} {s.hint}".strip() for s in kpi_specs]
    if max_risks > 0:
        queries.append(RISK_QUERY)

    for query in queries:
        for scored in retriever.retrieve(query, top_k=top_k, bm25_weight=bm25_weight):
            if scored.chunk.id not in seen:
                seen.add(scored.chunk.id)
                ordered.append(scored.chunk)
    return ordered


def run_extraction(
    doc: Document,
    retriever: HybridRetriever,
    provider: LLMProvider,
    kpi_specs: list[KPISpec],
    *,
    max_risks: int = 5,
    top_k: int = 5,
    bm25_weight: float = 0.5,
) -> ExtractionResult:
    context = _gather_context(retriever, kpi_specs, max_risks, top_k, bm25_weight)
    log.info(
        "extraction.context",
        document=doc.name,
        targets=len(kpi_specs),
        context_chunks=len(context),
        provider=provider.name,
    )
    request = ExtractionRequest(
        document_name=doc.name,
        document_chars=doc.chars,
        kpi_specs=kpi_specs,
        max_risks=max_risks,
        chunks=context,
    )
    return provider.extract(request)
