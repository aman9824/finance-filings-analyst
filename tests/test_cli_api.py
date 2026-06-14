"""CLI and API smoke tests — both call the same pipeline."""

from __future__ import annotations

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from filings_analyst.api import app as api_app
from filings_analyst.cli import app as cli_app
from filings_analyst.factory import default_samples_dir

runner = CliRunner()


def _sample() -> str:
    return str(default_samples_dir() / "acme_robotics_10k.txt")


def test_cli_markdown() -> None:
    result = runner.invoke(cli_app, ["analyze", _sample()])
    assert result.exit_code == 0, result.output
    assert "Total revenue" in result.output


def test_cli_json() -> None:
    result = runner.invoke(cli_app, ["analyze", _sample(), "--format", "json"])
    assert result.exit_code == 0
    assert '"citation_validity"' in result.output


def test_api_analyze_and_health() -> None:
    client = TestClient(api_app)
    assert client.get("/healthz").json()["status"] == "ok"

    text = "Item 7. MD&A\nTotal revenue for fiscal 2024 was $1,250.4 million."
    resp = client.post("/analyze", json={"text": text, "name": "snippet.txt"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["stats"]["citation_validity"] == 1.0
    assert any(k["key"] == "revenue" for k in body["kpis"])
