"""The LLM provider seam.

Extraction is the one place the system talks to a language model, so it is the one
place we abstract. ``LLMProvider.extract`` takes a fully-assembled, grounded request
(the target KPIs/risks plus the retrieved chunks, each labelled with its source span)
and returns raw, *unverified* findings. Verification happens downstream and is provider
-agnostic — so the mock and the real model are held to the exact same citation bar.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from filings_analyst.models import Chunk, KPISpec, RawFinding


class ExtractionRequest(BaseModel):
    document_name: str
    document_chars: int
    kpi_specs: list[KPISpec]
    max_risks: int = Field(default=5, ge=0, le=25)
    chunks: list[Chunk]


class ExtractionResult(BaseModel):
    findings: list[RawFinding]
    summary: str = ""


class LLMProvider(ABC):
    """Strategy interface for grounded structured extraction."""

    name: str = "base"

    @abstractmethod
    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        """Return raw findings for the requested targets, grounded in ``request.chunks``."""
        raise NotImplementedError
