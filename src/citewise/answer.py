"""The ask pipeline: retrieve -> relevance gate -> generate -> verify -> format.

Outcomes:
  * answered  — at least one claim survived verification;
  * not_found — nothing relevant retrieved, the model said the passages do not
                answer it, or every claim failed verification;
  * error     — the LLM provider failed (the retrieved passages are still
                returned, so the user is not left with nothing).
"""

import time
from dataclasses import asdict, dataclass, field

import psycopg

from citewise.categories import Category
from citewise.embeddings import Embedder, Reranker
from citewise.llm import LLMError
from citewise.retrieve import Hit, Retrieval, search
from citewise.verify import Rejected, VerifiedClaim, verify_claims


@dataclass
class Citation:
    number: int
    document_id: int
    title: str
    source: str
    section: str | None
    page_start: int | None
    page_end: int | None
    quote: str
    quote_start: int
    quote_end: int
    passage: str


@dataclass
class AnswerResult:
    question: str
    category: str
    status: str  # answered | not_found | error
    answer: str
    citations: list[Citation]
    provider: str
    model: str
    disclaimer: str | None = None
    message: str | None = None
    rejected_claims: int = 0
    best_similarity: float = 0.0
    usage: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    retrieved: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def ask(
    conn: psycopg.Connection,
    embedder: Embedder,
    provider,
    category: Category,
    question: str,
    reranker: Reranker | None = None,
    retrieval: Retrieval | None = None,
) -> AnswerResult:
    """Answer ``question``. Pass ``retrieval`` to reuse an existing search."""
    started = time.perf_counter()
    question = question.strip()
    base = {
        "question": question,
        "category": category.id,
        "provider": provider.name,
        "model": getattr(provider, "model", ""),
        "disclaimer": category.answer.disclaimer,
    }

    if retrieval is None:
        retrieval = search(conn, embedder, category, question, reranker)
    timings = dict(retrieval.timings_ms)
    retrieved = [_hit_summary(h) for h in retrieval.hits]

    if (
        not retrieval.hits
        or retrieval.best_similarity < category.retrieval.min_similarity
    ):
        timings["total"] = _ms(started)
        return AnswerResult(
            **base,
            status="not_found",
            answer="",
            citations=[],
            message="No passage in this collection is close enough to the question.",
            best_similarity=round(retrieval.best_similarity, 3),
            timings_ms=timings,
            retrieved=retrieved,
        )

    t = time.perf_counter()
    try:
        generation = provider.generate(
            question, retrieval.hits, category.answer.guidance
        )
    except LLMError as e:
        timings["generate"] = _ms(t)
        timings["total"] = _ms(started)
        return AnswerResult(
            **base,
            status="error",
            answer="",
            citations=[],
            message=str(e),
            best_similarity=round(retrieval.best_similarity, 3),
            timings_ms=timings,
            retrieved=retrieved,
        )
    timings["generate"] = _ms(t)
    base["model"] = generation.model

    kept, dropped = verify_claims(
        generation.draft.claims if generation.draft.answerable else [],
        retrieval.hits,
    )
    timings["total"] = _ms(started)
    if not kept:
        return AnswerResult(
            **base,
            status="not_found",
            answer="",
            citations=[],
            message=_not_found_message(generation.draft.answerable, dropped),
            rejected_claims=len(dropped),
            best_similarity=round(retrieval.best_similarity, 3),
            usage=generation.usage,
            timings_ms=timings,
            retrieved=retrieved,
        )

    text, citations = _compose(kept)
    return AnswerResult(
        **base,
        status="answered",
        answer=text,
        citations=citations,
        rejected_claims=len(dropped),
        best_similarity=round(retrieval.best_similarity, 3),
        usage=generation.usage,
        timings_ms=timings,
        retrieved=retrieved,
    )


def _compose(kept: list[VerifiedClaim]) -> tuple[str, list[Citation]]:
    """Join claims into prose with [n] markers; one number per distinct quote."""
    numbers: dict[tuple[int, int, int], int] = {}
    citations: list[Citation] = []
    sentences = []
    for vc in kept:
        key = (vc.hit.document_id, vc.quote_start, vc.quote_end)
        if key not in numbers:
            numbers[key] = len(numbers) + 1
            h = vc.hit
            citations.append(
                Citation(
                    number=numbers[key],
                    document_id=h.document_id,
                    title=h.title,
                    source=h.source,
                    section=h.section,
                    page_start=h.page_start,
                    page_end=h.page_end,
                    quote=vc.claim.quote,
                    quote_start=vc.quote_start,
                    quote_end=vc.quote_end,
                    passage=h.text,
                )
            )
        sentence = vc.claim.text.strip()
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        sentences.append(f"{sentence} [{numbers[key]}]")
    return " ".join(sentences), citations


def _not_found_message(model_said_answerable: bool, dropped: list[Rejected]) -> str:
    if not model_said_answerable:
        return "The retrieved passages do not answer this question."
    return (
        f"An answer was drafted but none of its {len(dropped)} claim(s) could be "
        "verified against the sources, so it is not shown."
    )


def _hit_summary(h: Hit) -> dict:
    return {
        "chunk_id": h.chunk_id,
        "title": h.title,
        "section": h.section,
        "page_start": h.page_start,
        "similarity": None if h.similarity is None else round(h.similarity, 3),
        "vector_rank": h.vector_rank,
        "keyword_rank": h.keyword_rank,
        "rerank_score": None if h.rerank_score is None else round(h.rerank_score, 3),
        "preview": h.text[:160],
    }


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)
