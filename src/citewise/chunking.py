"""Split a document into overlapping chunks for embedding and retrieval.

Design rules (see docs/HOW_IT_WORKS.md, section 1):

1. Every chunk is at most ``max_chars`` characters.
2. Chunks break at the most natural point available inside the window:
   paragraph break, then line break, then sentence end, then a space.
   A hard cut in the middle of a word is the last resort.
3. Consecutive chunks overlap by about ``overlap`` characters, so a fact that
   straddles a boundary is still whole in at least one chunk.
4. ``text[chunk.start:chunk.end] == chunk.text`` always holds. Citations point
   back into the original document with these offsets, so they must be exact.

This is the generic splitter. Category-specific splitters (Markdown headings
for Developer Docs, "Section 13" for Government & Law) will choose *where* the
natural boundaries are; this function decides how to cut within them.
"""

from dataclasses import dataclass

# Best boundary first. The text is cut just after the separator.
SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")


@dataclass(frozen=True)
class Chunk:
    text: str
    start: int  # offset of the first character in the original document
    end: int  # offset one past the last character (Python slice convention)
    index: int  # 0, 1, 2, ... in document order


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[Chunk]:
    """Return the chunks of ``text`` in document order. Empty input gives []."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    # A break is only accepted if the chunk it produces is reasonably full and
    # longer than the overlap. This guarantees every step moves forward and
    # avoids a stream of tiny chunks.
    min_break = max(max_chars // 2, overlap + 1)

    chunks: list[Chunk] = []
    n = len(text)
    pos = 0

    while pos < n:
        pos = _skip_whitespace(text, pos)
        if pos >= n:
            break

        limit = min(pos + max_chars, n)
        end = n if limit == n else _best_break(text, pos, limit, min_break)

        # Trailing whitespace is not content; keep it out of the chunk.
        content_end = end
        while content_end > pos and text[content_end - 1].isspace():
            content_end -= 1
        chunks.append(Chunk(text[pos:content_end], pos, content_end, len(chunks)))

        if end >= n:
            break

        # Step back by `overlap` for the next chunk, but always move forward,
        # and do not start in the middle of a word.
        next_pos = max(end - overlap, pos + 1)
        pos = _next_word_start(text, next_pos, end)

    return chunks


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk placed in its document: global offsets, section and pages."""

    text: str
    start: int
    end: int
    index: int
    section: str | None
    page_start: int | None
    page_end: int | None


def chunk_document(extracted, chunking) -> list[DocumentChunk]:
    """Split a whole document: by its sections first, then by size inside each.

    ``extracted`` is an ``extract.Extracted``; ``chunking`` a ``ChunkingConfig``.
    Offsets in the result refer to ``extracted.text``.
    """
    from citewise.sections import find_sections

    out: list[DocumentChunk] = []
    sections = find_sections(extracted.text, chunking.structure, chunking.section_label)
    for section in sections:
        body = extracted.text[section.start : section.end]
        for piece in chunk_text(body, chunking.max_chars, chunking.overlap):
            start = section.start + piece.start
            end = section.start + piece.end
            out.append(
                DocumentChunk(
                    text=piece.text,
                    start=start,
                    end=end,
                    index=len(out),
                    section=section.heading,
                    page_start=extracted.page_of(start),
                    page_end=extracted.page_of(max(start, end - 1)),
                )
            )
    return out


def _skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _best_break(text: str, pos: int, limit: int, min_break: int) -> int:
    """Where to cut a chunk that starts at ``pos`` and may not pass ``limit``."""
    for sep in SEPARATORS:
        i = text.rfind(sep, pos, limit)
        if i != -1:
            cut = i + len(sep)
            if cut - pos >= min_break:
                return cut
    return limit  # no acceptable natural boundary: hard cut


def _next_word_start(text: str, p: int, end: int) -> int:
    """Move ``p`` forward to the start of a word, without passing ``end``."""
    if p == 0 or text[p - 1].isspace() or text[p].isspace():
        return p
    q = p
    while q < end and not text[q].isspace():
        q += 1
    while q < end and text[q].isspace():
        q += 1
    return q if q < end else p  # no word start before `end`: keep the cut point
