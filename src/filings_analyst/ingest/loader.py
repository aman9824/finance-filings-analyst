"""Load a filing into a canonical, offset-stable text document.

All normalization (line endings, HTML→text, entity unescaping) happens here, *once*,
before any offsets are computed. The resulting ``Document.text`` is the single canonical
string that chunk spans, citations, and the verifier all index into. Never re-normalize
downstream — that would invalidate every offset.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from pydantic import BaseModel

_WS_RUN = re.compile(r"[ \t]{2,}")
_BLANK_RUN = re.compile(r"\n{3,}")
_HTMLISH = re.compile(r"<\s*(html|body|div|p|table|span|br|td)\b", re.IGNORECASE)


class Document(BaseModel):
    name: str
    text: str  # canonical, normalized — the source of truth for all offsets

    @property
    def chars(self) -> int:
        return len(self.text)


class _TextExtractor(HTMLParser):
    """Collapse HTML to text, inserting whitespace at block boundaries."""

    _BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "table", "section"}
    _DROP = {"script", "style", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: object) -> None:
        if tag in self._DROP:
            self._skip += 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._DROP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def _normalize(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    if _HTMLISH.search(text):
        parser = _TextExtractor()
        parser.feed(text)
        text = parser.text()
    text = _WS_RUN.sub(" ", text)
    text = _BLANK_RUN.sub("\n\n", text)
    return text.strip()


def load_text(content: str, name: str = "input") -> Document:
    """Build a Document from an in-memory string."""
    return Document(name=name, text=_normalize(content))


def load_file(path: str | Path) -> Document:
    """Load and normalize a filing from disk (.txt / .htm / .html)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Filing not found: {p}")
    return Document(name=p.name, text=_normalize(p.read_text(encoding="utf-8", errors="replace")))
