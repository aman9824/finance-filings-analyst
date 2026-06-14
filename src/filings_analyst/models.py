"""Domain models.

The whole anti-hallucination guarantee rests on *offset integrity*: a chunk knows
its character span in the source document, every finding points back to a chunk and
carries the model's supporting quote, and the verifier resolves that quote to a
concrete ``(start, end)`` span in the original text. A figure with no resolvable span
never becomes a KPI.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


# ── Retrieval primitives ─────────────────────────────────────────────────────
class Chunk(BaseModel):
    """A contiguous slice of the source document with its exact character span."""

    id: str
    text: str
    start: int = Field(ge=0, description="Char offset of chunk start in source")
    end: int = Field(ge=0, description="Char offset of chunk end (exclusive) in source")
    section: str | None = Field(default=None, description="Detected filing section, e.g. 'Item 1A'")


class ScoredChunk(BaseModel):
    chunk: Chunk
    score: float


# ── Extraction targets ───────────────────────────────────────────────────────
class KPISpec(BaseModel):
    """A KPI we want extracted. ``key`` is the stable id used by evals/mock."""

    key: str
    label: str
    hint: str = ""


class TargetKind(StrEnum):
    KPI = "kpi"
    RISK = "risk"


# ── Raw model output (pre-verification) ──────────────────────────────────────
class RawFinding(BaseModel):
    """What the LLM returns for one target before any verification."""

    key: str
    kind: TargetKind
    found: bool
    value: str | None = None  # raw value as written, e.g. "$1,234.5 million"
    unit: str | None = None
    period: str | None = None
    title: str | None = None  # for risks
    severity: str | None = None  # for risks: low|medium|high
    quote: str | None = None  # verbatim supporting span the model claims to cite
    chunk_id: str | None = None


# ── Verified output ──────────────────────────────────────────────────────────
class VerificationStatus(StrEnum):
    VERIFIED = "verified"  # quote is a verbatim substring of the source
    VALUE_NOT_IN_QUOTE = "value_not_in_quote"  # quote found, but the value isn't in it
    QUOTE_NOT_FOUND = "quote_not_found"  # quote is not present in the source (hallucinated)
    NOT_FOUND = "not_found"  # model abstained — no value claimed


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Citation(BaseModel):
    """A resolved, verifiable pointer back into the source document."""

    quote: str
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    chunk_id: str | None = None
    section: str | None = None


class KPI(BaseModel):
    key: str
    label: str
    value: str
    unit: str | None = None
    period: str | None = None
    citation: Citation


class RiskSignal(BaseModel):
    key: str
    title: str
    severity: Severity = Severity.MEDIUM
    citation: Citation


class RejectedFinding(BaseModel):
    """A finding that failed verification — surfaced for transparency, never as data."""

    key: str
    kind: TargetKind
    status: VerificationStatus
    claimed_value: str | None = None
    claimed_quote: str | None = None
    reason: str


class ReportStats(BaseModel):
    targets_requested: int
    findings_returned: int
    verified: int
    rejected: int
    abstained: int
    citation_validity: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)


class Report(BaseModel):
    """The final, audit-ready artifact. Everything in ``kpis``/``risks`` is verified."""

    document_name: str
    document_chars: int
    summary: str = ""
    kpis: list[KPI] = Field(default_factory=list)
    risks: list[RiskSignal] = Field(default_factory=list)
    rejected: list[RejectedFinding] = Field(default_factory=list)
    stats: ReportStats
    provider: str = "mock"
