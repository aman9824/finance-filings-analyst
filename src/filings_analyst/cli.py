"""Command-line interface.

    filings-analyst analyze data/samples/acme_robotics_10k.txt
    filings-analyst analyze filing.txt --format json --out report.json
    filings-analyst analyze filing.htm --provider vertex   # real Claude on Vertex

Output is forced to UTF-8 so quotes pulled from real filings render on any console.
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from filings_analyst import __version__
from filings_analyst.config import ProviderKind, get_settings
from filings_analyst.logging import configure_logging
from filings_analyst.pipeline import analyze_file
from filings_analyst.report.builder import render_markdown

# Real filings contain non-ASCII; never let the renderer crash on a cp1252 console.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

app = typer.Typer(add_completion=False, help="Extract cited KPIs & risks from SEC filings.")


@app.command()
def analyze(
    path: Path = typer.Argument(..., exists=True, readable=True, help="Filing (.txt/.htm/.html)"),
    fmt: str = typer.Option("md", "--format", "-f", help="Output format: md | json"),
    provider: str | None = typer.Option(None, "--provider", "-p", help="mock | vertex"),
    max_risks: int = typer.Option(5, "--max-risks", help="Max risk signals to surface"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write to file instead of stdout"),
) -> None:
    """Analyze a single filing and print (or write) a cited report."""
    settings = get_settings()
    if provider:
        settings = settings.model_copy(update={"llm_provider": ProviderKind(provider)})
    configure_logging(settings.log_level, settings.log_json)

    report = analyze_file(str(path), settings=settings, max_risks=max_risks)
    rendered = report.model_dump_json(indent=2) if fmt == "json" else render_markdown(report)

    if out:
        out.write_text(rendered, encoding="utf-8")
        typer.echo(f"Wrote {fmt} report to {out}")
    else:
        typer.echo(rendered)


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
