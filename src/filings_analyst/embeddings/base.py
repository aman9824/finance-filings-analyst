"""Embedder seam — turns text into vectors for the dense half of hybrid retrieval."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    name: str = "base"
    dim: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array of (ideally L2-normalized) vectors."""
        raise NotImplementedError
