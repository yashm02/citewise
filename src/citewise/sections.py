"""Find a document's own structure (headings or numbered sections).

Chunks never cross a section boundary, and every chunk carries its section's
label, so a citation can say "Section 13" or "Naming Conventions" instead of
only a page number. Which detector runs is chosen by the category config.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    start: int
    end: int
    heading: str | None  # None for text before the first heading


def find_sections(text: str, structure: str, label: str = "Section") -> list[Section]:
    if structure == "headings":
        marks = _heading_marks(text)
    elif structure == "legal":
        marks = _legal_marks(text, label)
        return _split_definitions(text, _to_sections(text, marks))
    elif structure == "none":
        marks = []
    else:
        raise ValueError(f"unknown structure style: {structure}")
    return _to_sections(text, marks)


def _to_sections(text: str, marks: list[tuple[int, str]]) -> list[Section]:
    """Turn (offset, heading) marks into contiguous sections covering the text."""
    sections: list[Section] = []
    if not marks or marks[0][0] > 0:
        first_end = marks[0][0] if marks else len(text)
        if text[:first_end].strip():
            sections.append(Section(0, first_end, None))
    for i, (start, heading) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(text)
        if text[start:end].strip():
            sections.append(Section(start, end, heading))
    return sections


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)
_RST_UNDERLINE = re.compile(r"^([=\-~^*+#\"'`])\1{2,}\s*$")


def _heading_marks(text: str) -> list[tuple[int, str]]:
    marks = [(m.start(), m.group(2).strip()) for m in _MD_HEADING.finditer(text)]

    # reStructuredText: a title line followed by an underline at least as long.
    offset = 0
    lines = text.split("\n")
    for i, line in enumerate(lines[:-1]):
        title, under = line.strip(), lines[i + 1].strip()
        if (
            title
            and _RST_UNDERLINE.match(under)
            and len(under) >= len(title)
            and not _RST_UNDERLINE.match(title)
        ):
            marks.append((offset, title))
        offset += len(line) + 1
    return sorted(set(marks))


# A section number such as "13." or "13A.", either at the start of a line or
# glued to the end of the previous sentence (common in OCR'd Gazette scans:
# "...this Act.13.\n(I) A promoter shall"). It must be followed by "(1)" (OCR
# may read it as "(I)" or "(l)") or by the capitalised start of the text.
_LEGAL = re.compile(
    r"(?:^|(?<=[.:;]))[ \t]*(\d{1,3})([A-Z]{0,2})\.[ \t]*(?:\n[ \t]*)?"
    r"(?=\((?:1|I|l)\)|[A-Z\[\"“'‘])",
    re.MULTILINE,
)
# "...under section 3.\n" is a reference, not a new section.
_REFERENCE = re.compile(
    r"(section|sub-section|clause|regulation|rule|chapter|schedule|paragraph|form)"
    r"[ \t]*$",
    re.IGNORECASE,
)
# (zm) “REIT” or “Real Estate Investment Trust” means ...
_DEFINITION = re.compile(
    r"\(([a-z]{1,3}\d?)\)\s*[\[\d\s]*[“\"]([^”\"\n]{2,80})[”\"][^\n]{0,80}?\b(?:means|includes)\b"
)
_MIN_DEFINITIONS = 3


def _split_definitions(text: str, sections: list[Section]) -> list[Section]:
    """Give each definition in a definitions clause its own section.

    A definitions section packs dozens of unrelated terms together, so one
    chunk's embedding averages many meanings and matches none of them well.
    Splitting per term lets "who is a Data Fiduciary?" match that definition.
    """
    out: list[Section] = []
    for s in sections:
        body = text[s.start : s.end]
        defs = list(_DEFINITION.finditer(body))
        if len(defs) < _MIN_DEFINITIONS:
            out.append(s)
            continue
        first = s.start + defs[0].start()
        if text[s.start : first].strip():
            out.append(Section(s.start, first, s.heading))
        for i, m in enumerate(defs):
            start = s.start + m.start()
            end = s.start + defs[i + 1].start() if i + 1 < len(defs) else s.end
            term = m.group(2).strip()
            where = (
                f"{s.heading}({m.group(1)})"
                if s.heading
                else f"Definition ({m.group(1)})"
            )
            out.append(Section(start, end, f"{where} “{term}”"))
    return out


_SUBSECTION_ONE = re.compile(r"\((?:1|I|l)\)")
_MAX_JUMP_STRONG = 10  # number followed by "(1)": strong evidence of a section
_MAX_JUMP_WEAK = 3  # number followed by a capital letter only


def _legal_marks(text: str, label: str) -> list[tuple[int, str]]:
    """Numbered sections, accepted only in (roughly) increasing order.

    Numbered lists inside a section restart at 1, and cross-references mention
    other section numbers. Requiring each accepted number to be the previous
    one or a little above it (and skipping "section 3." references) keeps both
    from being mistaken for new sections.

    Scanned documents lose some numbers to OCR errors. When numbers are skipped,
    the span is labelled as a range ("Sections 35–41") rather than claiming a
    precision the text cannot support.
    """
    found: list[tuple[int, int, str]] = []  # (offset, number, suffix)
    rejected_later: list[tuple[int, int]] = []  # (offset, number) not accepted
    last = 0
    for m in _LEGAL.finditer(text):
        number, suffix = int(m.group(1)), m.group(2)
        start = m.start(1)
        if _REFERENCE.search(text[max(0, start - 20) : start]):
            continue
        strong = bool(_SUBSECTION_ONE.match(text, m.end()))
        max_jump = _MAX_JUMP_STRONG if strong else _MAX_JUMP_WEAK
        if last <= number <= last + max_jump and (number > last or suffix):
            found.append((start, number, suffix))
            last = number
        elif number > last:
            rejected_later.append((start, number))

    marks: list[tuple[int, str]] = []
    for i, (start, number, suffix) in enumerate(found):
        if i + 1 < len(found):
            next_number = found[i + 1][1]
            if suffix or next_number <= number + 1:
                heading = f"{label} {number}{suffix}"
            else:
                heading = f"{label}s {number}–{next_number - 1}"
        else:
            # Section-like numbers after the last accepted one mean the
            # detector lost track; do not pretend the rest is one section.
            lost_track = any(o > start and n > number for o, n in rejected_later)
            heading = (
                f"{label}s {number} onwards"
                if lost_track
                else f"{label} {number}{suffix}"
            )
        marks.append((start, heading))
    return marks
