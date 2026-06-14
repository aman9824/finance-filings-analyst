"""Run the eval suite and gate on thresholds.

    python -m evals.run_evals          # mock provider (default) — deterministic, used in CI
    FA_LLM_PROVIDER=vertex python -m evals.run_evals   # score the real model

Exits non-zero if any threshold is missed, so CI fails when accuracy or citation validity
regress. This is what makes "eval-gated" real rather than a slogan.
"""

from __future__ import annotations

import sys

from evals.dataset import load_cases
from evals.metrics import Scorecard, score_case
from filings_analyst.config import get_settings
from filings_analyst.factory import build_embedder, build_provider
from filings_analyst.logging import configure_logging
from filings_analyst.pipeline import analyze_file


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    provider = build_provider(settings)
    embedder = build_embedder(settings)

    cases = load_cases()
    scores = []
    for case in cases:
        report = analyze_file(
            str(case.sample_path), settings=settings, provider=provider, embedder=embedder
        )
        scores.append(score_case(report, case.gold))

    card = Scorecard(cases=scores)

    print("\n=== Filings Analyst — Eval Scorecard ===")
    print(f"provider={provider.name} embedder={embedder.name} cases={len(scores)}\n")
    for c in scores:
        print(
            f"  {c.document:28} numeric={c.numeric_accuracy:5.0%} "
            f"({c.matched_kpis}/{c.total_kpis})  risk_recall={c.risk_recall:5.0%}  "
            f"cite_valid={c.citation_validity:5.0%}  halluc={c.hallucination_rate:5.0%}"
        )
    print(
        f"\n  AGGREGATE  numeric={card.numeric_accuracy:5.0%}  "
        f"risk_recall={card.risk_recall:5.0%}  cite_valid={card.citation_validity:5.0%}  "
        f"halluc={card.hallucination_rate:5.0%}"
    )

    failures: list[str] = []
    if card.numeric_accuracy < settings.min_numeric_accuracy:
        failures.append(
            f"numeric_accuracy {card.numeric_accuracy:.2%} < {settings.min_numeric_accuracy:.2%}"
        )
    if card.citation_validity < settings.min_citation_validity:
        failures.append(
            f"citation_validity {card.citation_validity:.2%} < {settings.min_citation_validity:.2%}"
        )
    if card.hallucination_rate > settings.max_hallucination_rate:
        failures.append(
            f"hallucination_rate {card.hallucination_rate:.2%} > {settings.max_hallucination_rate:.2%}"
        )

    if failures:
        print("\nFAIL — thresholds not met:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nPASS — all thresholds met.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
