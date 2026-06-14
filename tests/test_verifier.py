"""Verifier tests — the anti-hallucination guarantee, exercised directly."""

from __future__ import annotations

from filings_analyst.citations.verifier import verify
from filings_analyst.ingest.chunker import chunk_document
from filings_analyst.ingest.loader import Document
from filings_analyst.models import RawFinding, TargetKind, VerificationStatus
from filings_analyst.providers.base import ExtractionResult

KPI_LABELS = {"revenue": "Total revenue", "net_income": "Net income"}


def _result(*findings: RawFinding) -> ExtractionResult:
    return ExtractionResult(findings=list(findings), summary="")


def test_valid_citation_is_verified(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    quote = "Total revenue for fiscal 2024 was $1,250.4 million"
    f = RawFinding(
        key="revenue", kind=TargetKind.KPI, found=True,
        value="$1,250.4 million", quote=quote, chunk_id=chunks[0].id,
    )
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert len(out.kpis) == 1
    kpi = out.kpis[0]
    assert kpi.value == "$1,250.4 million"
    # Citation offsets point at the real text.
    assert sample_doc.text[kpi.citation.start : kpi.citation.end] == quote
    assert not out.rejected


def test_hallucinated_quote_is_rejected(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    f = RawFinding(
        key="revenue", kind=TargetKind.KPI, found=True,
        value="$9,999.9 million",
        quote="Total revenue for fiscal 2024 was $9,999.9 million",  # never in source
        chunk_id=chunks[0].id,
    )
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert not out.kpis
    assert len(out.rejected) == 1
    assert out.rejected[0].status == VerificationStatus.QUOTE_NOT_FOUND


def test_value_not_in_quote_is_rejected(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    # Quote is real, but the claimed value does not appear inside it.
    f = RawFinding(
        key="revenue", kind=TargetKind.KPI, found=True,
        value="$7,777.0 million",
        quote="Total revenue for fiscal 2024 was $1,250.4 million",
        chunk_id=chunks[0].id,
    )
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert not out.kpis
    assert out.rejected[0].status == VerificationStatus.VALUE_NOT_IN_QUOTE


def test_abstention_is_counted_not_rejected(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    f = RawFinding(key="eps_diluted", kind=TargetKind.KPI, found=False)
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert out.abstained == 1
    assert not out.kpis and not out.rejected


def test_risk_is_verified_without_value_check(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    quote = "We are also\nexposed to supply chain disruption risk that may materially impact production."
    f = RawFinding(
        key="risk_1", kind=TargetKind.RISK, found=True,
        title="Supply chain disruption", severity="high", quote=quote, chunk_id=chunks[0].id,
    )
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert len(out.risks) == 1
    assert out.risks[0].severity.value == "high"


def test_whitespace_tolerant_match(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    # Same words, re-flowed whitespace — should still resolve to a real span.
    f = RawFinding(
        key="net_income", kind=TargetKind.KPI, found=True,
        value="$142.0 million",
        quote="Net income was   $142.0 million", chunk_id=chunks[0].id,
    )
    out = verify(_result(f), sample_doc, chunks, KPI_LABELS)
    assert len(out.kpis) == 1
