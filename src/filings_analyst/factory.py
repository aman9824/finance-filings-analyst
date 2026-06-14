"""Dependency-injection factory: build the configured provider + embedder.

Vertex implementations are imported lazily so the ``anthropic`` package is a genuinely
optional dependency — a mock-only clone never imports it.
"""

from __future__ import annotations

import os
from pathlib import Path

from filings_analyst.config import ProviderKind, Settings
from filings_analyst.embeddings.base import Embedder
from filings_analyst.embeddings.mock import MockEmbedder
from filings_analyst.providers.base import LLMProvider
from filings_analyst.providers.mock import MockProvider


def default_samples_dir() -> Path:
    """Resolve the bundled sample/fixture directory (env override wins)."""
    env = os.environ.get("FA_SAMPLES_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data" / "samples"


def build_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider is ProviderKind.MOCK:
        return MockProvider(fixtures_dir=default_samples_dir())
    from filings_analyst.providers.vertex import VertexProvider  # lazy: optional dep

    return VertexProvider(settings)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder is ProviderKind.MOCK:
        return MockEmbedder()
    from filings_analyst.embeddings.vertex import VertexEmbedder  # lazy: optional dep

    return VertexEmbedder(settings)
