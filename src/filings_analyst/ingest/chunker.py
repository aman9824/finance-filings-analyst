"""Split a document into overlapping, section-labelled chunks with exact char spans.

Two ideas:
- **Section awareness**: SEC filings are organized into "Item N" sections; we tag each
  chunk with the most recent header so citations can say *where* in the filing a figure
  came from (e.g. "Item 1A. Risk Factors").
- **Offset exactness**: a chunk's ``text`` is always ``document.text[start:end]`` verbatim.
  Boundaries snap forward to the next sentence/line break so we don't slice a number in
  half, but the spans stay exact — this is what later makes citations verifiable.
"""

from __future__ import annotations

from filings_analyst.ingest.loader import Document
from filings_analyst.ingest.sections import build_section_index, section_for
from filings_analyst.models import Chunk


def _snap_forward(text: str, pos: int, hard_end: int, max_extra: int = 220) -> int:
    """Nudge ``pos`` forward to the next sentence/paragraph boundary, bounded."""
    if pos >= hard_end:
        return hard_end
    window_end = min(pos + max_extra, hard_end)
    candidates = [
        text.find("\n\n", pos, window_end),
        text.find(". ", pos, window_end),
        text.find("\n", pos, window_end),
    ]
    hits = [c for c in candidates if c != -1]
    if not hits:
        return pos
    # +1/+2 to include the delimiter so the chunk ends cleanly.
    boundary = min(hits)
    return min(boundary + (2 if text[boundary] == "." else 1), hard_end)


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Produce overlapping chunks with exact spans and section labels."""
    text = doc.text
    n = len(text)
    if n == 0:
        return []
    headers = build_section_index(text)
    chunks: list[Chunk] = []
    i = 0
    idx = 0
    while i < n:
        end = _snap_forward(text, min(i + size, n), n)
        end = max(end, i + 1)  # guarantee forward progress
        chunks.append(
            Chunk(
                id=f"c{idx:04d}",
                text=text[i:end],
                start=i,
                end=end,
                section=section_for(i, headers),
            )
        )
        idx += 1
        if end >= n:
            break
        nxt = end - overlap
        i = nxt if nxt > i else end
    return chunks
