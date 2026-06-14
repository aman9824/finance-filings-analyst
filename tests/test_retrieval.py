"""Retrieval tests — lexical, dense, and fused ranking behave sensibly."""

from __future__ import annotations

from filings_analyst.embeddings.mock import MockEmbedder
from filings_analyst.ingest.chunker import chunk_document
from filings_analyst.ingest.loader import Document
from filings_analyst.retrieval.bm25 import BM25Index
from filings_analyst.retrieval.hybrid import HybridRetriever
from filings_analyst.retrieval.vector import VectorIndex


def test_bm25_finds_exact_terms(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=200, overlap=30)
    idx = BM25Index(chunks)
    scores = idx.scores("operating margin")
    best = chunks[int(scores.argmax())]
    assert "margin" in best.text.lower()


def test_vector_returns_aligned_scores(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=200, overlap=30)
    idx = VectorIndex(chunks, MockEmbedder())
    scores = idx.scores("revenue and net income")
    assert scores.shape[0] == len(chunks)
    assert scores.max() > 0.0


def test_hybrid_ranks_relevant_chunk_first(sample_doc: Document) -> None:
    chunks = chunk_document(sample_doc, size=200, overlap=30)
    retriever = HybridRetriever(chunks, MockEmbedder())
    results = retriever.retrieve("total revenue for fiscal 2024", top_k=3, bm25_weight=0.5)
    assert results
    assert "revenue" in results[0].chunk.text.lower()
    # scores are sorted descending
    assert all(a.score >= b.score for a, b in zip(results, results[1:], strict=False))


def test_empty_document_is_safe() -> None:
    retriever = HybridRetriever([], MockEmbedder())
    assert retriever.retrieve("anything") == []
