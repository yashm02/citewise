from itertools import pairwise

from citewise.categories import ChunkingConfig
from citewise.chunking import chunk_document
from citewise.extract import Extracted
from citewise.sections import find_sections

LAW = """THE EXAMPLE ACT, 2026
An Act to provide for examples.
1. (1) This Act may be called the Example Act, 2026.
(2) It extends to the whole of India.
2. In this Act, unless the context otherwise requires,—
(a) "Authority" means the authority established under section 20;
(b) "promoter" means a person who constructs a building;
(c) "allottee" means the person to whom a plot has been allotted;
3. (1) No promoter shall advertise without registration under section 2.
(2) Nothing in sub-section (1) applies to small projects.
4. Every promoter shall apply in such form as may be prescribed."""


def headings(sections):
    return [s.heading for s in sections]


def test_legal_sections_and_definitions_are_found():
    found = headings(find_sections(LAW, "legal", "Section"))
    assert "Section 1" in found
    assert "Section 3" in found
    assert "Section 4" in found
    assert "Section 2(b) “promoter”" in found  # each definition is its own unit


def test_cross_references_are_not_new_sections():
    # "section 20;" and "section 2." appear in the text but are references.
    found = headings(find_sections(LAW, "legal", "Section"))
    assert "Section 20" not in found
    assert found.count("Section 2") <= 1


def test_ocr_style_glued_section_numbers():
    text = (
        "1. (1) Short title.\nend of section one.2.\n(I) A promoter shall not accept"
        " more than ten per cent.\n3. (1) Third section text."
    )
    assert headings(find_sections(text, "legal", "Section")) == [
        "Section 1",
        "Section 2",
        "Section 3",
    ]


def test_skipped_numbers_become_a_range_label():
    text = "1. (1) First.\n2. (1) Second.\n7. (1) Seventh.\n8. (1) Eighth."
    assert headings(find_sections(text, "legal", "Section")) == [
        "Section 1",
        "Sections 2–6",  # 3–6 were not seen; do not claim this is only section 2
        "Section 7",
        "Section 8",
    ]


def test_markdown_and_rst_headings():
    text = "Intro text.\n\n# Install\nRun it.\n\nUsage\n=====\n\nCall it.\n"
    assert headings(find_sections(text, "headings")) == [None, "Install", "Usage"]


def test_sections_cover_text_without_overlap():
    sections = find_sections(LAW, "legal", "Section")
    for a, b in pairwise(sections):
        assert a.end <= b.start


def test_chunk_document_carries_sections_and_pages():
    page2 = LAW.index("3. (1)")
    doc = Extracted(title="Example Act", text=LAW, page_starts=[0, page2])
    chunks = chunk_document(doc, ChunkingConfig(structure="legal", max_chars=200, overlap=20))
    assert all(doc.text[c.start : c.end] == c.text for c in chunks)
    s3 = next(c for c in chunks if c.section == "Section 3")
    assert s3.page_start == 2
    assert next(c for c in chunks if c.section == "Section 1").page_start == 1
