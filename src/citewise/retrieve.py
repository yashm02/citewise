"""Hybrid retrieval: vector search + keyword search -> fusion -> re-ranking.

  1. Vector search (pgvector, cosine): finds passages with the same *meaning*,
     even with different words ("advance payment" ~ "booking amount").
  2. Keyword search (Postgres full-text): finds exact terms the embedding may
     blur, such as section numbers, acronyms and identifiers ("PEP 8", "REIT").
  3. Reciprocal Rank Fusion merges the two ranked lists using ranks only, so
     the two very different score scales never need to be compared.
  4. A cross-encoder re-reads the question with each candidate and re-orders
     the top of the list.

The best raw vector similarity is returned too: if even the closest passage is
far from the question, the answer step says "not found" without an LLM call.
"""

import time
from dataclasses import dataclass, field

import psycopg

from citewise.categories import Category
from citewise.embeddings import Embedder, Reranker

RRF_K = 60  # standard constant; dampens the advantage of rank 1 over rank 2

_VECTOR_SQL = """
SELECT c.id, 1 - (c.embedding <=> %(q)s::vector) AS similarity
FROM chunks c
WHERE c.category = %(category)s
ORDER BY c.embedding <=> %(q)s::vector
LIMIT %(limit)s
"""

# OR together the question's stemmed words (a natural-language question rarely
# has *all* its words in one passage), then rank by term density.
_KEYWORD_SQL = """
WITH q AS (
    SELECT to_tsquery('english', string_agg(quote_literal(lexeme), ' | ')) AS query
    FROM unnest(tsvector_to_array(to_tsvector('english', %(text)s))) AS lexeme
)
SELECT c.id, ts_rank_cd(c.tsv, q.query) AS rank
FROM chunks c, q
WHERE c.category = %(category)s AND q.query IS NOT NULL AND c.tsv @@ q.query
ORDER BY rank DESC
LIMIT %(limit)s
"""

_DETAILS_SQL = """
SELECT c.id, c.document_id, d.title, d.source, c.section, c.page_start,
       c.page_end, c.start_char, c.end_char, c.text
FROM chunks c JOIN documents d ON d.id = c.document_id
WHERE c.id = ANY(%s)
"""


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    title: str
    source: str
    section: str | None
    page_start: int | None
    page_end: int | None
    start_char: int
    end_char: int
    text: str
    vector_rank: int | None = None
    keyword_rank: int | None = None
    similarity: float | None = None
    fused: float = 0.0
    rerank_score: float | None = None


@dataclass
class Retrieval:
    hits: list[Hit]
    best_similarity: float
    timings_ms: dict[str, float] = field(default_factory=dict)


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def search(
    conn: psycopg.Connection,
    embedder: Embedder,
    category: Category,
    question: str,
    reranker: Reranker | None = None,
) -> Retrieval:
    cfg = category.retrieval
    timings: dict[str, float] = {}

    t = time.perf_counter()
    query_vec = embedder.embed_query(question)
    timings["embed"] = _ms(t)

    t = time.perf_counter()
    with conn.transaction():
        # With a WHERE filter, a plain HNSW scan can return fewer rows than
        # asked; iterative scan keeps searching the graph until it has enough.
        conn.execute("SET LOCAL hnsw.iterative_scan = 'relaxed_order'")
        vector_rows = conn.execute(
            _VECTOR_SQL,
            {"q": query_vec, "category": category.id, "limit": cfg.candidates},
        ).fetchall()
    timings["vector_search"] = _ms(t)

    t = time.perf_counter()
    keyword_rows = conn.execute(
        _KEYWORD_SQL,
        {"text": question, "category": category.id, "limit": cfg.candidates},
    ).fetchall()
    timings["keyword_search"] = _ms(t)

    vector_ids = [r[0] for r in vector_rows]
    keyword_ids = [r[0] for r in keyword_rows]
    similarity = {r[0]: float(r[1]) for r in vector_rows}
    fused = rrf([vector_ids, keyword_ids])
    if not fused:
        return Retrieval([], 0.0, timings)

    ordered = sorted(fused, key=fused.get, reverse=True)[: cfg.candidates]
    details = {row[0]: row for row in conn.execute(_DETAILS_SQL, (ordered,)).fetchall()}
    hits = [
        Hit(
            *details[cid],
            vector_rank=vector_ids.index(cid) + 1 if cid in similarity else None,
            keyword_rank=keyword_ids.index(cid) + 1 if cid in keyword_ids else None,
            similarity=similarity.get(cid),
            fused=fused[cid],
        )
        for cid in ordered
    ]

    if reranker is not None and cfg.rerank and len(hits) > 1:
        t = time.perf_counter()
        scores = reranker.score(question, [_passage_for_model(h) for h in hits])
        for h, s in zip(hits, scores, strict=True):
            h.rerank_score = s
        hits.sort(key=lambda h: h.rerank_score, reverse=True)
        timings["rerank"] = _ms(t)

    best = max(similarity.values()) if similarity else 0.0
    return Retrieval(hits[: cfg.top_k], best, timings)


def _passage_for_model(hit: Hit) -> str:
    return f"{hit.title} — {hit.section}\n{hit.text}" if hit.section else hit.text


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
