"""Add a document: extract -> split -> embed -> store, in one transaction.

Re-adding the same file to the same category is a no-op (matched by SHA-256
of the bytes), so ingestion can be re-run safely.
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import psycopg

from citewise.categories import Category
from citewise.chunking import chunk_document
from citewise.embeddings import Embedder
from citewise.extract import extract


@dataclass
class IngestReport:
    document_id: int
    title: str
    chunks: int
    duplicate: bool
    seconds: float


def ingest_bytes(
    conn: psycopg.Connection,
    embedder: Embedder,
    category: Category,
    filename: str,
    data: bytes,
    title: str | None = None,
) -> IngestReport:
    started = time.perf_counter()
    sha = hashlib.sha256(data).hexdigest()
    existing = conn.execute(
        "SELECT id, title, (SELECT count(*) FROM chunks WHERE document_id = d.id) "
        "FROM documents d WHERE category = %s AND sha256 = %s",
        (category.id, sha),
    ).fetchone()
    if existing:
        return IngestReport(existing[0], existing[1], existing[2], True, 0.0)

    extracted = extract(Path(filename), data)
    chunks = chunk_document(extracted, category.chunking)
    if not chunks:
        raise ValueError(f"{filename}: no text to index")
    # Embed the section label together with the text, so a chunk that only
    # says "the promoter shall not..." still matches a question about RERA.
    vectors = embedder.embed_passages(
        [f"{c.section}\n{c.text}" if c.section else c.text for c in chunks]
    )

    with conn.transaction():
        doc_id = conn.execute(
            "INSERT INTO documents (category, title, source, sha256, text, page_starts)"
            " VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
            (
                category.id,
                title or extracted.title,
                filename,
                sha,
                extracted.text,
                extracted.page_starts,
            ),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (document_id, category, chunk_index, section,"
                " page_start, page_end, start_char, end_char, text, embedding)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                [
                    (
                        doc_id,
                        category.id,
                        c.index,
                        c.section,
                        c.page_start,
                        c.page_end,
                        c.start,
                        c.end,
                        c.text,
                        vec,
                    )
                    for c, vec in zip(chunks, vectors, strict=True)
                ],
            )
    return IngestReport(
        doc_id,
        title or extracted.title,
        len(chunks),
        False,
        round(time.perf_counter() - started, 2),
    )


def ingest_path(
    conn: psycopg.Connection,
    embedder: Embedder,
    category: Category,
    path: Path,
    title: str | None = None,
) -> IngestReport:
    return ingest_bytes(conn, embedder, category, path.name, path.read_bytes(), title)
