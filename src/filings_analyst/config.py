"""Typed, validated configuration loaded from environment / `.env`.

Single source of truth for runtime knobs. Everything has a default that makes the
pipeline run offline with the deterministic mock provider, so a fresh clone works
with zero setup. Real Vertex usage only needs the `FA_VERTEX_*` block.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderKind(StrEnum):
    MOCK = "mock"
    VERTEX = "vertex"


class Settings(BaseSettings):
    """Application settings. Prefix every env var with ``FA_`` (e.g. ``FA_TOP_K``)."""

    model_config = SettingsConfigDict(
        env_prefix="FA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Provider selection ──────────────────────────────────────────────────
    llm_provider: ProviderKind = ProviderKind.MOCK
    embedder: ProviderKind = ProviderKind.MOCK

    # ── Retrieval ───────────────────────────────────────────────────────────
    top_k: int = Field(default=5, ge=1, le=50)
    bm25_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    chunk_size: int = Field(default=900, ge=100, le=5000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    # ── Eval gate thresholds ────────────────────────────────────────────────
    min_numeric_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    min_citation_validity: float = Field(default=1.0, ge=0.0, le=1.0)
    max_hallucination_rate: float = Field(default=0.0, ge=0.0, le=1.0)

    # ── Logging ─────────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_json: bool = False

    # ── Vertex AI (only used when provider/embedder == vertex) ──────────────
    vertex_project_id: str = "ford-bbfd8f90a37aa7c3fcd1ded7"
    # Claude (Opus 4.x) is served on the GLOBAL endpoint, not a regional one.
    vertex_region: str = "global"
    # Vertex text-embedding models are REGIONAL (not on the global endpoint).
    vertex_embed_region: str = "us-central1"
    llm_model: str = "claude-opus-4-8"
    embed_model: str = "text-embedding-005"
    request_timeout_s: int = Field(default=120, ge=1, le=600)
    max_retries: int = Field(default=4, ge=0, le=10)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_smaller_than_size(cls, v: int, info) -> int:  # type: ignore[no-untyped-def]
        size = info.data.get("chunk_size", 900)
        if v >= size:
            raise ValueError(f"chunk_overlap ({v}) must be < chunk_size ({size})")
        return v


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return process-wide settings (cached). Call ``get_settings.cache_clear()`` in tests."""
    return Settings()
