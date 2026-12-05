"""Model wrappers behind small protocols so tests can inject fakes and you can
swap in hosted embeddings (Voyage, Cohere, etc.) without touching the pipeline."""
from __future__ import annotations

from typing import Protocol

from qdrant_client import models as qm


class DenseEmbedder(Protocol):
    dim: int
    def embed_docs(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_docs(self, texts: list[str]) -> list[qm.SparseVector]: ...
    def embed_query(self, text: str) -> qm.SparseVector: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedDense:
    def __init__(self, model: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self._m = TextEmbedding(model, cache_dir=cache_dir)
        self.dim = len(next(iter(self._m.embed(["probe"]))))

    def embed_docs(self, texts):
        return [v.tolist() for v in self._m.passage_embed(texts)]

    def embed_query(self, text):
        return next(iter(self._m.query_embed(text))).tolist()


class FastEmbedBM25:
    """BM25 term weights as a sparse vector. Qdrant applies IDF at query time
    (Modifier.IDF), so IDF stays correct as the corpus grows; no index rebuilds."""

    def __init__(self, model: str, cache_dir: str | None = None):
        from fastembed import SparseTextEmbedding

        self._m = SparseTextEmbedding(model, cache_dir=cache_dir)

    @staticmethod
    def _to_qm(e) -> qm.SparseVector:
        return qm.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())

    def embed_docs(self, texts):
        return [self._to_qm(e) for e in self._m.embed(texts)]

    def embed_query(self, text):
        return self._to_qm(next(iter(self._m.query_embed(text))))


class FastEmbedCrossEncoder:
    def __init__(self, model: str, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._m = TextCrossEncoder(model, cache_dir=cache_dir)

    def score(self, query, texts):
        if not texts:
            return []
        return [float(s) for s in self._m.rerank(query, texts)]
