"""Real embedder — Vertex AI text embeddings (e.g. ``text-embedding-005``).

Uses the ``vertexai`` SDK (part of ``google-cloud-aiplatform``) with ADC auth. Batched to
stay within the API's per-request item limit. Imported lazily so the dependency is optional.
"""

from __future__ import annotations

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

from filings_analyst.config import Settings
from filings_analyst.embeddings.base import Embedder

_BATCH = 200  # Vertex caps items per request; stay comfortably under it.


class VertexEmbedder(Embedder):
    name = "vertex"

    def __init__(self, settings: Settings) -> None:
        import vertexai
        from vertexai.language_models import TextEmbeddingModel

        vertexai.init(project=settings.vertex_project_id, location=settings.vertex_embed_region)
        self._model = TextEmbeddingModel.from_pretrained(settings.embed_model)
        self.settings = settings
        # Probe dimensionality once with a trivial input.
        self.dim = len(self._embed_batch(["dimension probe"])[0])

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=1, max=20))
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [e.values for e in self._model.get_embeddings(texts)]

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim or 1), dtype=np.float32)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), _BATCH):
            vectors.extend(self._embed_batch(texts[i : i + _BATCH]))
        return np.asarray(vectors, dtype=np.float32)
