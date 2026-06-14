"""Citation verification — the trust core of the system.

Every finding the model returns is *independently re-checked* against the canonical
source text. A finding is promoted to a KPI / risk signal only if:

1. its quote is found verbatim in the source (exact, or whitespace-tolerant) — resolving
   to a concrete ``(start, end)`` span; and
2. (KPIs only) the reported numeric value actually appears inside that span.

Anything else is rejected and recorded for transparency, never surfaced as data. This is
what turns "the model promised it cited a source" into "we proved it did."
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from filings_analyst.ingest.loader import Document
from filings_analyst.ingest.sections import build_section_index, section_for
from filings_analyst.models import (
    KPI,
    Chunk,
    Citation,
    RawFinding,
    RejectedFinding,
    RiskSignal,
    Severity,
    TargetKind,
    VerificationStatus,
)
from filings_analyst.providers.base import ExtractionResult

_NUM_CORE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_WS = re.compile(r"\s+")


class VerifiedExtraction(BaseModel):
    kpis: list[KPI] = []
    risks: list[RiskSignal] = []
    rejected: list[RejectedFinding] = []
    abstained: int = 0


def _label_for(key: str, kpi_labels: dict[str, str]) -> str:
    return kpi_labels.get(key, key.replace("_", " ").title())


def _find_span(source: str, quote: str, chunk: Chunk | None) -> tuple[int, int] | None:
    """Resolve a quote to an exact (start, end) span in the source, or None."""
    q = quote.strip()
    if not q:
        return None
    # 1. Exact match inside the cited chunk (cheapest, most precise).
    if chunk is not None:
        local = chunk.text.find(q)
        if local != -1:
            return chunk.start + local, chunk.start + local + len(q)
    # 2. Exact match anywhere in the source.
    pos = source.find(q)
    if pos != -1:
        return pos, pos + len(q)
    # 3. Whitespace-tolerant match (model may have re-flowed spaces/newlines).
    #    Tokenize on whitespace and rejoin with \s+ so any run of whitespace matches.
    tokens = [re.escape(t) for t in q.split()]
    if tokens:
        m = re.search(r"\s+".join(tokens), source)
        if m:
            return m.start(), m.end()
    return None


def _value_in_span(value: str, span_text: str) -> bool:
    """True if the value's numeric core appears in the cited span (whitespace-insensitive)."""
    core = _NUM_CORE.search(value or "")
    if core is None:
        # Non-numeric value (e.g. a textual metric) — quote verification alone suffices.
        return True
    span_norm = _WS.sub("", span_text)
    return _WS.sub("", core.group()) in span_norm


def _severity(raw: str | None) -> Severity:
    try:
        return Severity(raw.lower()) if raw else Severity.MEDIUM
    except ValueError:
        return Severity.MEDIUM


def verify(
    result: ExtractionResult,
    doc: Document,
    chunks: list[Chunk],
    kpi_labels: dict[str, str],
) -> VerifiedExtraction:
    by_id = {c.id: c for c in chunks}
    section_index = build_section_index(doc.text)
    out = VerifiedExtraction()

    for f in result.findings:
        if not f.found:
            out.abstained += 1
            continue

        if not f.quote:
            out.rejected.append(_reject(f, VerificationStatus.QUOTE_NOT_FOUND, "no quote provided"))
            continue

        chunk = by_id.get(f.chunk_id) if f.chunk_id else None
        span = _find_span(doc.text, f.quote, chunk)
        if span is None:
            out.rejected.append(
                _reject(f, VerificationStatus.QUOTE_NOT_FOUND, "quote not found in source")
            )
            continue

        start, end = span
        span_text = doc.text[start:end]
        # Recover the containing chunk by offset (for chunk_id) if the model didn't name one.
        if chunk is None:
            chunk = next((c for c in chunks if c.start <= start < c.end), None)
        citation = Citation(
            quote=span_text,
            start=start,
            end=end,
            chunk_id=chunk.id if chunk else None,
            # Section comes from the citation's exact offset, not the chunk start — a chunk
            # may straddle a header, so offset-precise labelling is the correct attribution.
            section=section_for(start, section_index),
        )

        if f.kind == TargetKind.KPI:
            if not f.value or not _value_in_span(f.value, span_text):
                out.rejected.append(
                    _reject(f, VerificationStatus.VALUE_NOT_IN_QUOTE, "value not present in cited span")
                )
                continue
            out.kpis.append(
                KPI(
                    key=f.key,
                    label=_label_for(f.key, kpi_labels),
                    value=f.value,
                    unit=f.unit,
                    period=f.period,
                    citation=citation,
                )
            )
        else:  # risk
            out.risks.append(
                RiskSignal(
                    key=f.key,
                    title=f.title or span_text[:80],
                    severity=_severity(f.severity),
                    citation=citation,
                )
            )

    return out


def _reject(f: RawFinding, status: VerificationStatus, reason: str) -> RejectedFinding:
    return RejectedFinding(
        key=f.key,
        kind=f.kind,
        status=status,
        claimed_value=f.value,
        claimed_quote=f.quote,
        reason=reason,
    )
