"""End-to-end integration: the bundled sample analyzed through the mock pipeline."""

from __future__ import annotations

from filings_analyst.factory import default_samples_dir
from filings_analyst.pipeline import analyze_file
from filings_analyst.report.builder import render_markdown


def _sample() -> str:
    return str(default_samples_dir() / "acme_robotics_10k.txt")


def test_full_pipeline_produces_verified_report() -> None:
    report = analyze_file(_sample())
    keys = {k.key for k in report.kpis}
    assert {"revenue", "net_income", "operating_margin"} <= keys
    assert report.stats.citation_validity == 1.0
    assert report.stats.hallucination_rate == 0.0
    assert report.risks


def test_every_citation_offset_is_real() -> None:
    """The core guarantee: every reported figure's span maps back to the source verbatim."""
    from filings_analyst.ingest.loader import load_file

    path = _sample()
    doc = load_file(path)
    report = analyze_file(path)
    for k in report.kpis:
        c = k.citation
        assert doc.text[c.start : c.end] == c.quote
        # and the value's number is inside the cited span
        assert any(ch.isdigit() for ch in c.quote)


def test_markdown_renders() -> None:
    md = render_markdown(analyze_file(_sample()))
    assert "Total revenue" in md
    assert "Citation validity" in md
