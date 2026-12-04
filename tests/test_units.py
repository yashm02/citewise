"""Fast unit tests: categories, extraction, fusion, verification, providers."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from citewise.categories import load_categories
from citewise.extract import UnsupportedFile, extract
from citewise.llm import (
    AnthropicProvider,
    Claim,
    DraftAnswer,
    ExtractiveProvider,
    GeminiProvider,
    LLMError,
    build_prompt,
)
from citewise.retrieve import Hit, rrf
from citewise.verify import locate_quote, verify_claims


def hit(text: str, start: int = 100, **kw) -> Hit:
    base = {
        "chunk_id": 1,
        "document_id": 1,
        "title": "Doc",
        "source": "doc.md",
        "section": "S1",
        "page_start": None,
        "page_end": None,
        "start_char": start,
        "end_char": start + len(text),
        "text": text,
    }
    base.update(kw)
    return Hit(**base)


# ---------------------------------------------------------------- categories


def test_all_category_files_load_and_are_valid():
    cats = load_categories()
    assert {"developer_docs", "government_law", "finance_tax", "custom"} <= set(cats)
    for c in cats.values():
        assert c.chunking.overlap < c.chunking.max_chars
        assert 0 < c.retrieval.min_similarity < 1


# ---------------------------------------------------------------- extraction


def test_extract_markdown_title_and_text():
    ex = extract(Path("guide.md"), b"# Install Guide\n\nRun ``uv sync``.\n")
    assert ex.title == "Install Guide"
    assert "uv sync" in ex.text
    assert ex.page_of(5) is None


def test_extract_html_drops_scripts():
    html = (
        b"<html><head><title>T</title><script>evil()</script></head>"
        b"<body><p>Hello</p></body></html>"
    )
    ex = extract(Path("p.html"), html)
    assert ex.title == "T" and "Hello" in ex.text and "evil" not in ex.text


def test_extract_normalises_ligatures():
    assert "fine" in extract(Path("a.txt"), "ﬁne".encode()).text


def test_extract_rejects_unknown_types():
    with pytest.raises(UnsupportedFile):
        extract(Path("photo.jpg"), b"...")


# ---------------------------------------------------------------- fusion


def test_rrf_rewards_items_found_by_both_methods():
    scores = rrf([[1, 2, 3], [3, 4]])
    assert max(scores, key=scores.get) == 3  # in both lists
    assert scores[1] > scores[4]  # rank 1 beats rank 2


# ---------------------------------------------------------------- verification


def test_quote_found_despite_spacing_and_case():
    passage = "The promoter shall not accept\nmore than   ten per cent of the cost."
    assert locate_quote("shall not accept more than TEN per cent", passage) is not None


def test_typographic_quotes_and_dashes_match():
    passage = "“Data Fiduciary” means any person — alone or jointly."
    assert locate_quote('"Data Fiduciary" means any person - alone', passage) is not None


def test_invented_quote_is_rejected():
    passage = "The promoter shall not accept more than ten per cent."
    assert locate_quote("may accept up to twenty per cent", passage) is None


def test_verify_claims_keeps_true_drops_false_and_maps_offsets():
    h = hit("Use 4 spaces per indentation level. Limit lines to 79 characters.", start=500)
    kept, dropped = verify_claims(
        [
            Claim(
                text="Indent with four spaces.",
                source=1,
                quote="Use 4 spaces per indentation level",
            ),
            Claim(
                text="Lines may be 120 long.",
                source=1,
                quote="Limit lines to 120 characters",
            ),
            Claim(
                text="Out of range.",
                source=7,
                quote="Use 4 spaces per indentation level",
            ),
        ],
        [h],
    )
    assert len(kept) == 1 and len(dropped) == 2
    assert (kept[0].quote_start, kept[0].quote_end) == (
        500,
        500 + len("Use 4 spaces per indentation level"),
    )


# ---------------------------------------------------------------- providers


def test_prompt_numbers_passages_and_shows_where_they_come_from():
    prompt = build_prompt(
        "Q?",
        [
            hit("Alpha text."),
            hit("Beta text.", section="Section 13", page_start=4, page_end=4),
        ],
    )
    assert "[1] (Doc, S1)" in prompt and "[2] (Doc, Section 13, p. 4)" in prompt


def test_extractive_provider_quotes_the_best_sentence():
    gen = ExtractiveProvider().generate(
        "how many spaces for indentation",
        [hit("Intro. Use 4 spaces per indentation level. Other.")],
        "",
    )
    assert gen.draft.claims[0].quote == "Use 4 spaces per indentation level."


DRAFT = {
    "answerable": True,
    "claims": [{"text": "Four spaces.", "source": 1, "quote": "Use 4 spaces"}],
}


DRAFT_JSON = json.dumps(DRAFT)


def fake_anthropic(stop_reason="end_turn", text=DRAFT_JSON):
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        return SimpleNamespace(
            stop_reason=stop_reason,
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=120, output_tokens=30),
            model="claude-opus-5-5",
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    return client, calls


def test_anthropic_provider_requests_structured_json_and_parses_it():
    client, calls = fake_anthropic()
    gen = AnthropicProvider("claude-opus-5-5", "low", client=client).generate(
        "Q?", [hit("Use 4 spaces.")], ""
    )
    assert gen.draft == DraftAnswer.model_validate(DRAFT)
    assert gen.usage == {"input_tokens": 120, "output_tokens": 30}
    assert calls["output_config"]["format"]["type"] == "json_schema"
    assert calls["fallbacks"] == "default"


def test_anthropic_refusal_and_bad_json_become_llm_errors():
    for client, _ in (
        fake_anthropic(stop_reason="refusal"),
        fake_anthropic(text="not json"),
    ):
        with pytest.raises(LLMError):
            AnthropicProvider("claude-opus-5-5", "low", client=client).generate(
                "Q?", [hit("x y z")], ""
            )


def test_gemini_provider_falls_back_to_the_next_model():
    from google.genai import errors

    tried = []

    def generate_content(model, contents, config):
        tried.append(model)
        if model == "busy-model":
            raise errors.ServerError(503, {"error": {"message": "overloaded"}})
        return SimpleNamespace(text=json.dumps(DRAFT), usage_metadata=None)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    gen = GeminiProvider(["busy-model", "good-model"], api_key="x", client=client).generate(
        "Q?", [hit("t")], ""
    )
    assert tried == ["busy-model", "good-model"] and gen.model == "good-model"


def test_gemini_circuit_breaker_skips_a_failing_model_for_a_while():
    from google.genai import errors

    now = [0.0]
    tried = []

    def generate_content(model, contents, config):
        tried.append(model)
        if model == "busy":
            raise errors.ServerError(503, {"error": {"message": "overloaded"}})
        return SimpleNamespace(text=json.dumps(DRAFT), usage_metadata=None)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    provider = GeminiProvider(["busy", "ok"], api_key="x", client=client, clock=lambda: now[0])
    provider.generate("Q?", [hit("t")], "")
    provider.generate("Q?", [hit("t")], "")  # "busy" is cooling down: not tried again
    assert tried == ["busy", "ok", "ok"]
    now[0] = GeminiProvider.COOLDOWN_S + 1
    provider.generate("Q?", [hit("t")], "")  # cooldown over: tried again
    assert tried[-2:] == ["busy", "ok"]
