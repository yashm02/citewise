"""PostgreSQL schema and connection pool. pgvector adds the `vector` type.

Two indexes do the searching:
  * HNSW on `embedding` (cosine distance) for meaning-based search;
  * GIN on `tsv` (Postgres full-text) for exact-word search.
`meta` records which embedding model built the vectors: vectors from two
different models are not comparable, so a mismatch is refused, not mixed.
"""

from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    category    TEXT NOT NULL,
    title       TEXT NOT NULL,
    source      TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    text        TEXT NOT NULL,
    page_starts INTEGER[] NOT NULL DEFAULT '{{}}',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (category, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    category    TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    section     TEXT,
    page_start  INTEGER,
    page_end    INTEGER,
    start_char  INTEGER NOT NULL,
    end_char    INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   vector({dim}) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    to_tsvector('english', coalesce(section, '') || ' ' || text)
                ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_category ON chunks (category);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
"""


class EmbeddingModelMismatch(RuntimeError):
    pass


def _configure(conn: psycopg.Connection) -> None:
    register_vector(conn)


def make_pool(
    database_url: str, min_size: int = 1, max_size: int = 5
) -> ConnectionPool:
    # The extension must exist before register_vector can find the type.
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    return ConnectionPool(
        database_url,
        min_size=min_size,
        max_size=max_size,
        configure=_configure,
        open=True,
    )


@contextmanager
def connection(pool: ConnectionPool):
    with pool.connection() as conn:
        yield conn


def init_schema(conn: psycopg.Connection, embedding_model: str, dim: int) -> None:
    """Create tables if missing and check the stored vectors match the model."""
    conn.execute(SCHEMA.format(dim=dim))
    row = conn.execute(
        "SELECT value FROM meta WHERE key = 'embedding_model'"
    ).fetchone()
    if row is None:
        conn.execute(
            "INSERT INTO meta (key, value) VALUES ('embedding_model', %s), "
            "('embedding_dim', %s)",
            (embedding_model, str(dim)),
        )
    elif row[0] != embedding_model:
        raise EmbeddingModelMismatch(
            f"database vectors were built with '{row[0]}', but the configured "
            f"model is '{embedding_model}'. Run `citewise reset --yes` and "
            "re-ingest, or switch the model back."
        )
    conn.commit()


def reset(conn: psycopg.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks, documents, meta CASCADE")
    conn.commit()
