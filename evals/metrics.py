"""Eval metrics.

- **numeric_accuracy** — of the gold KPIs, the fraction the system reported with a matching
  numeric value (comparison is on the numeric core, so "$1,250.4 million" == "1250.4").
- **risk_recall** — fraction of expected risk keywords surfaced in some verified risk's quote.
- **citation_validity / hallucination_rate** — taken from the report (every reported figure
  is verified, so on a correct run validity is 1.0 and hallucination 0.0).
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from evals.dataset import GoldLabels
from filings_analyst.models import Report

_NUM_CORE = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")


def _norm_num(value: str | None) -> str | None:
    m = _NUM_CORE.search(value or "")
    return m.group().replace(",", "").replace(" ", "") if m else None


class CaseScore(BaseModel):
    document: str
    numeric_accuracy: float
    risk_recall: float
    citation_validity: float
    hallucination_rate: float
    matched_kpis: int
    total_kpis: int


def score_case(report: Report, gold: GoldLabels) -> CaseScore:
    reported = {k.key: k.value for k in report.kpis}
    matched = 0
    for key, gold_value in gold.kpis.items():
        if key in reported and _norm_num(reported[key]) == _norm_num(gold_value):
            matched += 1
    total = len(gold.kpis)

    risk_text = " ".join(r.citation.quote.lower() + " " + r.title.lower() for r in report.risks)
    kws = gold.expected_risk_keywords
    risk_hits = sum(1 for kw in kws if kw.lower() in risk_text)

    return CaseScore(
        document=report.document_name,
        numeric_accuracy=matched / total if total else 1.0,
        risk_recall=risk_hits / len(kws) if kws else 1.0,
        citation_validity=report.stats.citation_validity,
        hallucination_rate=report.stats.hallucination_rate,
        matched_kpis=matched,
        total_kpis=total,
    )


class Scorecard(BaseModel):
    cases: list[CaseScore]

    @property
    def numeric_accuracy(self) -> float:
        return _mean([c.numeric_accuracy for c in self.cases])

    @property
    def risk_recall(self) -> float:
        return _mean([c.risk_recall for c in self.cases])

    @property
    def citation_validity(self) -> float:
        return _mean([c.citation_validity for c in self.cases])

    @property
    def hallucination_rate(self) -> float:
        return _mean([c.hallucination_rate for c in self.cases])


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
