"""Builds the long-lived pieces once: database pool, models, answer provider.

Loading an embedding model takes seconds, so the CLI and the API create one
Runtime and reuse it for every request. Tests inject lightweight fakes.
"""

from pathlib import Path

from citewise import db
from citewise.config import Settings
from citewise.embeddings import (
    CrossEncoderReranker,
    Embedder,
    FastEmbedEmbedder,
    Reranker,
)
from citewise.llm import make_provider


class Runtime:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        provider=None,
        use_reranker: bool = True,
    ):
        self.settings = settings
        self.pool = db.make_pool(settings.database_url)
        cache = str(Path(settings.model_cache_dir).expanduser())
        self.embedder = embedder or FastEmbedEmbedder(
            settings.embedding_model, cache, settings.embedding_dim
        )
        if reranker is None and use_reranker:
            reranker = CrossEncoderReranker(settings.rerank_model, cache)
        self.reranker = reranker
        self.provider = provider or make_provider(settings)
        with self.pool.connection() as conn:
            db.init_schema(conn, self.embedder.name, self.embedder.dim)

    def close(self) -> None:
        self.pool.close()
