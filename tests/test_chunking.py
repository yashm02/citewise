from itertools import pairwise

import pytest

from citewise.chunking import chunk_text

PARAGRAPH = (
    "The promoter shall not accept a sum more than ten per cent of the cost of "
    "the apartment as an advance payment without first entering into a written "
    "agreement for sale. "
)


def long_doc(paragraphs: int = 12) -> str:
    return "\n\n".join(f"Section {i}. " + PARAGRAPH * 3 for i in range(paragraphs))


def test_empty_and_whitespace_give_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n\n\t ") == []


def test_short_text_is_one_chunk_without_surrounding_whitespace():
    chunks = chunk_text("  Hello world.  ", max_chars=100, overlap=10)
    assert [c.text for c in chunks] == ["Hello world."]


def test_no_chunk_exceeds_max_chars_and_none_is_empty():
    for c in chunk_text(long_doc(), max_chars=300, overlap=50):
        assert 0 < len(c.text) <= 300


def test_offsets_point_back_into_the_original_text():
    doc = long_doc()
    for c in chunk_text(doc, max_chars=300, overlap=50):
        assert doc[c.start : c.end] == c.text


def test_every_word_of_the_document_is_in_some_chunk():
    doc = long_doc()
    chunks = chunk_text(doc, max_chars=300, overlap=50)
    covered = set()
    for c in chunks:
        covered.update(range(c.start, c.end))
    missing = [i for i, ch in enumerate(doc) if not ch.isspace() and i not in covered]
    assert missing == []


def test_consecutive_chunks_overlap():
    chunks = chunk_text(long_doc(), max_chars=300, overlap=50)
    assert len(chunks) > 2
    for a, b in pairwise(chunks):
        assert b.start < a.end, "next chunk should start inside the previous one"
        assert b.start > a.start, "chunks must move forward"


def test_prefers_paragraph_breaks():
    doc = "First paragraph " * 10 + "\n\n" + "Second paragraph " * 10
    first = chunk_text(doc, max_chars=250, overlap=20)[0]
    assert first.text.endswith("First paragraph")  # cut at the blank line


def test_chunks_do_not_start_mid_word():
    doc = long_doc()
    for c in chunk_text(doc, max_chars=300, overlap=50)[1:]:
        assert doc[c.start - 1].isspace(), f"chunk {c.index} starts mid-word"


def test_text_without_any_spaces_is_hard_cut():
    chunks = chunk_text("x" * 2500, max_chars=1000, overlap=100)
    assert all(len(c.text) <= 1000 for c in chunks)
    assert chunks[-1].end == 2500


def test_indexes_are_sequential():
    chunks = chunk_text(long_doc(), max_chars=300, overlap=50)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    "max_chars, overlap", [(100, 100), (100, 150), (0, 0), (100, -1)]
)
def test_invalid_settings_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("anything", max_chars=max_chars, overlap=overlap)
