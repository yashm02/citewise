"""Turn an uploaded file into plain text, remembering where each PDF page starts.

Supported: PDF, Markdown, reStructuredText, plain text, HTML.
Text is Unicode-normalised (NFKC) so ligatures such as "ﬁ" become "fi" and
search and quote checks behave predictably. All character offsets used later
(chunks, citations) refer to this normalised text, which is stored in full.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".markdown", ".rst", ".txt", ".html", ".htm"}


class UnsupportedFile(ValueError):
    pass


@dataclass
class Extracted:
    title: str
    text: str
    # Offset in `text` where each page begins (page 1 is index 0). Empty for
    # formats without pages.
    page_starts: list[int] = field(default_factory=list)

    def page_of(self, offset: int) -> int | None:
        """1-based page containing ``offset``, or None for unpaged formats."""
        if not self.page_starts:
            return None
        page = 0
        for i, start in enumerate(self.page_starts):
            if start <= offset:
                page = i
            else:
                break
        return page + 1


def extract(path: Path, data: bytes | None = None) -> Extracted:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedFile(
            f"{path.name}: unsupported type (use {', '.join(sorted(SUPPORTED))})"
        )
    raw = data if data is not None else path.read_bytes()
    if suffix == ".pdf":
        return _pdf(path, raw)
    text = raw.decode("utf-8", errors="replace")
    if suffix in {".html", ".htm"}:
        return _html(path, text)
    text = _normalise(text)
    return Extracted(title=_title_from_text(text, path), text=text)


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+\n", "\n", text)  # trailing spaces at line ends


def _pdf(path: Path, raw: bytes) -> Extracted:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw))
    parts: list[str] = []
    starts: list[int] = []
    offset = 0
    for page in reader.pages:
        page_text = _normalise(page.extract_text() or "").strip()
        starts.append(offset)
        parts.append(page_text)
        offset += len(page_text) + 2  # the "\n\n" joiner below
    text = "\n\n".join(parts)
    if not text.strip():
        raise UnsupportedFile(
            f"{path.name}: no extractable text (scanned PDF? OCR is not supported)"
        )
    meta_title = (reader.metadata.title if reader.metadata else None) or ""
    title = meta_title.strip() or _title_from_text(text, path)
    return Extracted(title=title, text=text, page_starts=starts)


def _html(path: Path, html: str) -> Extracted:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = _normalise(soup.get_text("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return Extracted(title=title or _title_from_text(text, path), text=text)


def _title_from_text(text: str, path: Path) -> str:
    for line in text.splitlines()[:60]:
        if line.startswith("Title:"):  # PEP / RFC style header
            return line.removeprefix("Title:").strip()
    for line in text.splitlines()[:20]:
        line = line.strip().lstrip("#").strip()
        if 3 <= len(line) <= 120 and not set(line) <= set("=-~*^"):
            return line
    return path.stem
