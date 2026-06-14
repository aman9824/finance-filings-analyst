"""Discover and load the labelled eval dataset.

Each `<name>.gold.json` next to a `<name>.txt` sample defines the ground truth: the
expected KPI values and the risk keywords that should be surfaced. Adding a new labelled
filing to `data/samples/` automatically extends the eval set — no code change.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from filings_analyst.factory import default_samples_dir


class GoldLabels(BaseModel):
    document: str
    kpis: dict[str, str]
    expected_risk_keywords: list[str] = []


class EvalCase(BaseModel):
    sample_path: Path
    gold: GoldLabels

    model_config = {"arbitrary_types_allowed": True}


def load_cases(samples_dir: Path | None = None) -> list[EvalCase]:
    base = samples_dir or default_samples_dir()
    cases: list[EvalCase] = []
    for gold_path in sorted(base.glob("*.gold.json")):
        gold = GoldLabels.model_validate_json(gold_path.read_text(encoding="utf-8"))
        sample = base / gold.document
        if not sample.exists():
            raise FileNotFoundError(f"Gold file {gold_path.name} references missing {gold.document}")
        cases.append(EvalCase(sample_path=sample, gold=gold))
    if not cases:
        raise FileNotFoundError(f"No *.gold.json eval cases found in {base}")
    return cases
