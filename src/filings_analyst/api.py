"""Minimal FastAPI surface — the same pipeline, over HTTP.

    uvicorn filings_analyst.api:app --reload
    POST /analyze  {"text": "...filing text...", "name": "acme.txt", "max_risks": 5}
    GET  /healthz
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from filings_analyst import __version__
from filings_analyst.models import Report
from filings_analyst.pipeline import analyze_text

app = FastAPI(title="AI Filings Analyst", version=__version__)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw filing text (or HTML)")
    name: str = Field(default="input", description="Document name for labelling")
    max_risks: int = Field(default=5, ge=0, le=25)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/analyze", response_model=Report)
def analyze(req: AnalyzeRequest) -> Report:
    return analyze_text(req.text, name=req.name, max_risks=req.max_risks)
