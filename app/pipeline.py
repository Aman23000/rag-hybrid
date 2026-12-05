from __future__ import annotations

import hashlib
import logging
import time

from app.config import Settings
from app.generate import NOT_FOUND, Generator
from app.ingest.chunker import chunk_document, doc_id_for
from app.ingest.loaders import load_bytes
from app.models import Reranker
from app.schemas import (IngestResult, QueryRequest, QueryResponse,
                         RetrieveResponse, Segment)
from app.store import HybridStore

log = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, settings: Settings, store: HybridStore,
                 reranker: Reranker, generator: Generator):
        self.s, self.store, self.reranker, self.gen = settings, store, reranker, generator

    # ---------------- ingest ----------------
    def ingest(self, name: str, data: bytes, source: str | None = None,
               acl: list[str] | None = None) -> IngestResult:
        source = source or name
        acl = acl or ["public"]
        doc_id = doc_id_for(source)
        content_hash = hashlib.sha256(data + ",".join(sorted(acl)).encode()).hexdigest()[:16]

        if self.store.doc_hash(doc_id) == content_hash:
            return IngestResult(doc_id=doc_id, source=source, status="unchanged", chunks=0)

        doc = load_bytes(name, data)
        chunks = chunk_document(doc, source, content_hash, acl,
                                self.s.chunk_target_words, self.s.chunk_overlap_sentences)
        # Replace, don't append: stale chunks of an edited doc must not be served.
        self.store.delete_doc(doc_id)
        if not chunks:
            return IngestResult(doc_id=doc_id, source=source, status="empty", chunks=0)
        self.store.upsert(chunks)
        log.info("indexed %s: %d chunks", source, len(chunks))
        return IngestResult(doc_id=doc_id, source=source, status="indexed", chunks=len(chunks))

    # ---------------- query ----------------
    def query(self, req: QueryRequest, groups: list[str]) -> QueryResponse:
        t = {}
        ranked, top, abstain = self._retrieve(req, groups, t)

        debug = None
        if req.debug:
            debug = {"timings": t, "candidates": _describe(ranked)}

        # Abstain before spending tokens if nothing is plausibly relevant.
        if abstain:
            return QueryResponse(answer=NOT_FOUND, segments=[Segment(text=NOT_FOUND)],
                                 citations=[], abstained=True,
                                 grounding={"reason": "low_retrieval_score"}, debug=debug)

        t0 = time.perf_counter()
        answer, segments, citations, grounding, meta = self.gen.answer(req.question, top)
        t["generate_ms"] = _ms(t0)
        if debug is not None:
            debug["llm"] = meta
        return QueryResponse(answer=answer, segments=segments, citations=citations,
                             grounding=grounding, debug=debug)


    def retrieve(self, req: QueryRequest, groups: list[str]) -> RetrieveResponse:
        """Hybrid search + rerank only. No LLM call, so it costs nothing to run."""
        t: dict = {}
        ranked, top, abstain = self._retrieve(req, groups, t)
        return RetrieveResponse(
            would_abstain=abstain,
            results=[{**d, "text": c.chunk.text}
                     for d, c in zip(_describe(top), top)],
            candidates=_describe(ranked) if req.debug else None,
            timings=t,
        )

    def _retrieve(self, req: QueryRequest, groups: list[str], t: dict):
        t0 = time.perf_counter()
        candidates = self.store.hybrid_search(
            req.question, groups=groups, doc_ids=req.doc_filter,
            dense_k=self.s.dense_prefetch, sparse_k=self.s.sparse_prefetch,
            limit=self.s.fused_candidates)
        t["retrieve_ms"] = _ms(t0)

        t0 = time.perf_counter()
        scores = self.reranker.score(req.question, [c.chunk.embed_text for c in candidates])
        for c, sc in zip(candidates, scores):
            c.rerank_score = sc
        ranked = sorted(candidates, key=lambda c: c.rerank_score or 0, reverse=True)
        top = ranked[: req.top_k or self.s.final_k]
        t["rerank_ms"] = _ms(t0)

        abstain = not top or (top[0].rerank_score or -1e9) < self.s.min_rerank_score
        return ranked, top, abstain


def _describe(chunks) -> list[dict]:
    return [{"chunk_id": c.chunk.chunk_id, "source": c.chunk.source,
             "title": c.chunk.title, "section": c.chunk.section,
             "fused": round(c.fused_score, 4),
             "rerank": round(c.rerank_score or 0, 3)} for c in chunks]


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
