"""Eval harness test — the gate that protects accuracy in CI."""

from __future__ import annotations

from evals.dataset import load_cases
from evals.metrics import Scorecard, score_case

from filings_analyst.config import get_settings
from filings_analyst.pipeline import analyze_file


def test_eval_thresholds_met() -> None:
    settings = get_settings()
    cases = load_cases()
    scores = [score_case(analyze_file(str(c.sample_path), settings=settings), c.gold) for c in cases]
    card = Scorecard(cases=scores)

    assert card.numeric_accuracy >= settings.min_numeric_accuracy
    assert card.citation_validity >= settings.min_citation_validity
    assert card.hallucination_rate <= settings.max_hallucination_rate
