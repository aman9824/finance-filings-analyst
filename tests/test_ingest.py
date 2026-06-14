"""Ingest tests — the offset-integrity guarantees everything else depends on."""

from __future__ import annotations

from filings_analyst.ingest.chunker import chunk_document
from filings_analyst.ingest.loader import Document, load_text


def test_offset_integrity(sample_doc: Document) -> None:
    """Every chunk's text must equal the exact source slice at its span."""
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    assert chunks
    for c in chunks:
        assert sample_doc.text[c.start : c.end] == c.text
        assert 0 <= c.start < c.end <= sample_doc.chars


def test_chunks_cover_document(sample_doc: Document) -> None:
    """Union of chunk spans should cover the whole document (overlap allowed)."""
    chunks = chunk_document(sample_doc, size=300, overlap=50)
    assert chunks[0].start == 0
    assert chunks[-1].end == sample_doc.chars
    # No gaps: each chunk starts at or before the previous chunk's end.
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.start <= prev.end


def test_section_detection(sample_doc: Document) -> None:
    sections = {c.section for c in chunk_document(sample_doc, size=200, overlap=30)}
    assert any(s and "Item 1A" in s for s in sections)
    assert any(s and "Item 7" in s for s in sections)


def test_html_is_stripped() -> None:
    doc = load_text("<html><body><p>Revenue was $5 million.</p><script>x()</script></body></html>")
    assert "<p>" not in doc.text
    assert "x()" not in doc.text  # script content dropped
    assert "Revenue was $5 million." in doc.text


def test_crlf_normalized() -> None:
    doc = load_text("line one\r\nline two\r\n")
    assert "\r" not in doc.text
