"""Text -> vectors. The default model runs locally (no API key, no cost).

BGE models are trained asymmetrically: questions and passages are embedded
slightly differently (`query_embed` vs `passage_embed`), which improves search
quality, so the two operations are kept separate here.
"""

import hashlib
import math
import re
from typing import Protocol


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    """BAAI/bge-small-en-v1.5 through fastembed (ONNX runtime, CPU, ~65 MB)."""

    def __init__(self, model_name: str, cache_dir: str, dim: int):
        from fastembed import TextEmbedding

        self.name = model_name
        self.dim = dim
        self._model = TextEmbedding(model_name, cache_dir=cache_dir)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(texts, batch_size=32)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed([text]))).tolist()


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests: no download, no model.

    Similar wording gives similar vectors, which is enough to test the
    pipeline end to end. It does not understand meaning; never use it for real.
    """

    def __init__(self, dim: int = 384):
        self.name = "hash-test"
        self.dim = dim

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            h = int(hashlib.md5(word.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Reads question and passage *together* and scores relevance.

    Slower than vector search (one model pass per pair), so it only re-orders
    the few dozen candidates that search already found.
    """

    def __init__(self, model_name: str, cache_dir: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, cache_dir=cache_dir)

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [float(s) for s in self._model.rerank(query, passages)]
