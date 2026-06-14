"""Deterministic, zero-credential provider.

Two modes, in priority order:

1. **Fixture** — if ``<fixtures_dir>/<document-stem>.mock.json`` exists, return it verbatim.
   Bundled samples ship a fixture authored to match the gold labels, so ``make demo``
   and CI are byte-stable and citation-valid.

2. **Heuristic** — otherwise, pull *real* spans out of the retrieved chunks with simple
   keyword + number matching. Every quote is a genuine substring of the source, so the
   citation verifier exercises end-to-end on arbitrary input.

This is explicitly **not** the AI. It is a deterministic stand-in so reviewers can run the
whole pipeline — retrieval, extraction shape, verification, reporting — with no model and
no credentials. The real intelligence lives in :class:`~filings_analyst.providers.vertex.VertexProvider`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from filings_analyst.models import Chunk, RawFinding, TargetKind
from filings_analyst.providers.base import ExtractionRequest, ExtractionResult, LLMProvider

# A number, optionally prefixed with a currency sign and suffixed with a scale/unit.
_NUMBER_RE = re.compile(
    r"\$?\s?-?\d[\d,]*(?:\.\d+)?\s?(?:%|million|billion|trillion|thousand|bps)?",
    re.IGNORECASE,
)
_RISK_KEYWORDS = (
    "risk",
    "adversely",
    "uncertain",
    "competition",
    "litigation",
    "regulat",
    "decline",
    "volatil",
    "disrupt",
    "cybersecurity",
    "supply chain",
)
_HIGH_SEVERITY = ("material", "significant", "substantial", "going concern")


def _sentence_around(text: str, idx: int, max_len: int = 320) -> tuple[str, int, int]:
    """Return the sentence containing ``text[idx]`` plus its (start, end) within ``text``."""
    start = text.rfind(". ", 0, idx)
    start = 0 if start == -1 else start + 2
    end = text.find(". ", idx)
    end = len(text) if end == -1 else end + 1
    if end - start > max_len:  # clamp pathological runaway "sentences"
        start = max(start, idx - max_len // 2)
        end = min(end, idx + max_len // 2)
    return text[start:end].strip(), start, end


class MockProvider(LLMProvider):
    name = "mock"

    def __init__(self, fixtures_dir: Path | str | None = None) -> None:
        self.fixtures_dir = Path(fixtures_dir) if fixtures_dir else None

    # ── fixtures ─────────────────────────────────────────────────────────────
    def _load_fixture(self, document_name: str) -> ExtractionResult | None:
        if not self.fixtures_dir:
            return None
        stem = Path(document_name).stem
        path = self.fixtures_dir / f"{stem}.mock.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return ExtractionResult.model_validate(data)

    # ── heuristic ────────────────────────────────────────────────────────────
    def _heuristic_kpi(self, key: str, terms: list[str], chunks: list[Chunk]) -> RawFinding:
        for chunk in chunks:
            low = chunk.text.lower()
            for term in terms:
                pos = low.find(term.lower())
                if pos == -1:
                    continue
                m = _NUMBER_RE.search(chunk.text, pos)
                if not m or not any(c.isdigit() for c in m.group()):
                    continue
                quote, _, _ = _sentence_around(chunk.text, m.start())
                return RawFinding(
                    key=key,
                    kind=TargetKind.KPI,
                    found=True,
                    value=m.group().strip(),
                    quote=quote,
                    chunk_id=chunk.id,
                )
        return RawFinding(key=key, kind=TargetKind.KPI, found=False)

    def _heuristic_risks(self, max_risks: int, chunks: list[Chunk]) -> list[RawFinding]:
        seen: set[str] = set()
        out: list[RawFinding] = []
        for chunk in chunks:
            low = chunk.text.lower()
            for kw in _RISK_KEYWORDS:
                pos = low.find(kw)
                if pos == -1:
                    continue
                quote, _, _ = _sentence_around(chunk.text, pos)
                norm = quote.lower()
                if len(quote) < 25 or norm in seen:
                    continue
                seen.add(norm)
                severity = "high" if any(h in norm for h in _HIGH_SEVERITY) else "medium"
                out.append(
                    RawFinding(
                        key=f"risk_{len(out) + 1}",
                        kind=TargetKind.RISK,
                        found=True,
                        title=quote[:80].rstrip(".,; ") + ("..." if len(quote) > 80 else ""),
                        severity=severity,
                        quote=quote,
                        chunk_id=chunk.id,
                    )
                )
                if len(out) >= max_risks:
                    return out
        return out

    # ── interface ────────────────────────────────────────────────────────────
    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        fixture = self._load_fixture(request.document_name)
        if fixture is not None:
            return fixture

        findings: list[RawFinding] = []
        for spec in request.kpi_specs:
            terms = [spec.label, *(spec.hint.split(",") if spec.hint else [])]
            terms = [t.strip() for t in terms if t.strip()]
            findings.append(self._heuristic_kpi(spec.key, terms, request.chunks))
        findings.extend(self._heuristic_risks(request.max_risks, request.chunks))

        n_kpi = sum(1 for f in findings if f.kind == TargetKind.KPI and f.found)
        n_risk = sum(1 for f in findings if f.kind == TargetKind.RISK)
        summary = (
            f"Mock analysis of {request.document_name}: extracted {n_kpi} KPI(s) and "
            f"{n_risk} risk signal(s) via deterministic heuristics (no model called)."
        )
        return ExtractionResult(findings=findings, summary=summary)
