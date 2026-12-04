"""End-to-end against a real Postgres + pgvector (throwaway database).

The fake HashEmbedder scores similarity lower than the real model, so these
tests use each category with a test-scale "not found" threshold. The real
thresholds are calibrated by `citewise eval` with the real model.
"""

import pytest
from fastapi.testclient import TestClient

from citewise import categories as categories_mod
from citewise.answer import ask
from citewise.api import create_app
from citewise.ingest import ingest_bytes

TEST_MIN_SIMILARITY = 0.25


def get_category(category_id: str):
    real = categories_mod.get_category(category_id)
    retrieval = real.retrieval.model_copy(update={"min_similarity": TEST_MIN_SIMILARITY})
    return real.model_copy(update={"retrieval": retrieval})


@pytest.fixture
def test_thresholds(monkeypatch):
    monkeypatch.setattr("citewise.api.get_category", get_category)


STYLE = b"""# Style Guide

## Indentation
Use 4 spaces per indentation level. Tabs should be avoided.

## Line Length
Limit all lines to a maximum of 79 characters.

## Naming
Class names should normally use the CapWords convention.
"""

COOKING = b"""# Recipes

## Dal
Boil lentils with turmeric and salt until soft.
"""


def test_ingest_search_and_cited_answer(runtime):
    dev = get_category("developer_docs")
    with runtime.pool.connection() as conn:
        report = ingest_bytes(conn, runtime.embedder, dev, "style.md", STYLE)
        assert report.chunks >= 3 and not report.duplicate

        result = ask(
            conn,
            runtime.embedder,
            runtime.provider,
            dev,
            "How many spaces per indentation level?",
        )
        assert result.status == "answered"
        cite = result.citations[0]
        assert cite.section == "Indentation"
        doc_text = conn.execute(
            "SELECT text FROM documents WHERE id = %s", (cite.document_id,)
        ).fetchone()[0]
        # The citation points at the exact characters of the quote.
        assert "4 spaces per indentation level" in doc_text[cite.quote_start : cite.quote_end]


def test_same_file_is_not_indexed_twice(runtime):
    dev = get_category("developer_docs")
    with runtime.pool.connection() as conn:
        first = ingest_bytes(conn, runtime.embedder, dev, "style.md", STYLE)
        second = ingest_bytes(conn, runtime.embedder, dev, "copy-of-style.md", STYLE)
        assert second.duplicate and second.document_id == first.document_id
        assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 1


def test_categories_are_isolated(runtime):
    dev, custom = get_category("developer_docs"), get_category("custom")
    with runtime.pool.connection() as conn:
        ingest_bytes(conn, runtime.embedder, custom, "recipes.md", COOKING)
        result = ask(
            conn,
            runtime.embedder,
            runtime.provider,
            dev,
            "How do I cook lentils with turmeric?",
        )
        assert result.status == "not_found"  # the recipe lives in another category


def test_unrelated_question_is_not_found(runtime):
    dev = get_category("developer_docs")
    with runtime.pool.connection() as conn:
        ingest_bytes(conn, runtime.embedder, dev, "style.md", STYLE)
        result = ask(
            conn,
            runtime.embedder,
            runtime.provider,
            dev,
            "Which football club won the league?",
        )
        assert result.status == "not_found" and result.citations == []


def test_api_upload_ask_and_context(runtime, test_thresholds):
    app = create_app(runtime=runtime)
    with TestClient(app) as client:
        cats = {c["id"]: c for c in client.get("/api/categories").json()}
        assert "government_law" in cats

        up = client.post(
            "/api/categories/developer_docs/documents",
            files={"file": ("style.md", STYLE, "text/markdown")},
        )
        assert up.status_code == 200 and up.json()["chunks"] >= 3

        bad = client.post(
            "/api/categories/developer_docs/documents",
            files={"file": ("photo.jpg", b"...", "image/jpeg")},
        )
        assert bad.status_code == 415
        assert (
            client.post("/api/ask", json={"category": "nope", "question": "anything"}).status_code
            == 404
        )

        r = client.post(
            "/api/ask",
            json={
                "category": "developer_docs",
                "question": "What is the maximum line length?",
            },
        ).json()
        assert r["status"] == "answered"
        c = r["citations"][0]
        ctx = client.get(
            f"/api/documents/{c['document_id']}/context",
            params={"start": c["quote_start"], "end": c["quote_end"]},
        ).json()
        assert "79 characters" in ctx["quote"]
        assert client.get("/").status_code == 200
