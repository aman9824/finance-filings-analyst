"""Filing section detection (shared by the chunker and the citation verifier).

SEC filings are organized into "Item N" / "PART N" sections. We index header offsets once
and answer "which section contains this character offset?" — used both to label chunks and,
more precisely, to label each verified citation by its exact position.
"""

from __future__ import annotations

import re

# "Item 1A. Risk Factors", "Item 7. Management's Discussion...", "PART II"
_SECTION_RE = re.compile(
    r"(?im)^\s*((?:item\s+\d+[a-z]?\.?|part\s+[ivx]+\.?)[^\n]{0,90})",
)


_MAX_LABEL = 46


def _shorten(label: str) -> str:
    """Trim verbose headers (e.g. the full MD&A title) at a word boundary for display."""
    if len(label) <= _MAX_LABEL:
        return label
    cut = label[:_MAX_LABEL].rsplit(" ", 1)[0]
    return cut + "..."


def build_section_index(text: str) -> list[tuple[int, str]]:
    """Return sorted ``(offset, label)`` for each detected section header."""
    out: list[tuple[int, str]] = []
    for m in _SECTION_RE.finditer(text):
        label = _shorten(re.sub(r"\s+", " ", m.group(1)).strip().rstrip("."))
        out.append((m.start(1), label))
    return out


def section_for(offset: int, index: list[tuple[int, str]]) -> str | None:
    """Most recent header at or before ``offset`` (linear scan; few headers per filing)."""
    current: str | None = None
    for pos, label in index:
        if pos <= offset:
            current = label
        else:
            break
    return current
