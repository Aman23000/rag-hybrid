"""Qdrant holds BOTH the dense vectors and the BM25 sparse vectors in one
collection. One store means one filter language (ACLs, doc filters), one
backup, and no in-process BM25 index that drifts between API replicas."""
from __future__ import annotations

import logging

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from app.models import DenseEmbedder, SparseEmbedder
from app.schemas import Chunk, RetrievedChunk

log = logging.getLogger(__name__)

DENSE, SPARSE = "dense", "bm25"


class HybridStore:
    def __init__(self, client: QdrantClient, collection: str,
                 dense: DenseEmbedder, sparse: SparseEmbedder):
        self.client, self.collection = client, collection
        self.dense, self.sparse = dense, sparse
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: qm.VectorParams(size=self.dense.dim,
                                                   distance=qm.Distance.COSINE)},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        for field, schema in (("doc_id", qm.PayloadSchemaType.KEYWORD),
                              ("acl", qm.PayloadSchemaType.KEYWORD),
                              ("content_hash", qm.PayloadSchemaType.KEYWORD)):
            try:
                self.client.create_payload_index(self.collection, field, schema)
            except Exception:  # local/in-memory mode ignores payload indexes
                pass
        log.info("created collection %s (dim=%d)", self.collection, self.dense.dim)

    # ---------- write path ----------
    def doc_hash(self, doc_id: str) -> str | None:
        pts, _ = self.client.scroll(
            self.collection, limit=1, with_payload=["content_hash"],
            scroll_filter=qm.Filter(must=[qm.FieldCondition(
                key="doc_id", match=qm.MatchValue(value=doc_id))]),
        )
        return pts[0].payload.get("content_hash") if pts else None

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete(self.collection, points_selector=qm.FilterSelector(
            filter=qm.Filter(must=[qm.FieldCondition(
                key="doc_id", match=qm.MatchValue(value=doc_id))])))

    def upsert(self, chunks: list[Chunk], batch: int = 64) -> None:
        for i in range(0, len(chunks), batch):
            part = chunks[i:i + batch]
            texts = [c.embed_text for c in part]
            dvecs, svecs = self.dense.embed_docs(texts), self.sparse.embed_docs(texts)
            self.client.upsert(self.collection, points=[
                qm.PointStruct(id=c.chunk_id,
                               vector={DENSE: d, SPARSE: s},
                               payload=c.model_dump())
                for c, d, s in zip(part, dvecs, svecs)
            ], wait=True)

    # ---------- read path ----------
    def hybrid_search(self, query: str, *, groups: list[str],
                      doc_ids: list[str] | None, dense_k: int, sparse_k: int,
                      limit: int) -> list[RetrievedChunk]:
        must = [qm.FieldCondition(key="acl", match=qm.MatchAny(any=groups + ["public"]))]
        if doc_ids:
            must.append(qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=doc_ids)))
        flt = qm.Filter(must=must)

        res = self.client.query_points(
            self.collection,
            prefetch=[
                qm.Prefetch(query=self.dense.embed_query(query), using=DENSE,
                            limit=dense_k, filter=flt),
                qm.Prefetch(query=self.sparse.embed_query(query), using=SPARSE,
                            limit=sparse_k, filter=flt),
            ],
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [RetrievedChunk(chunk=Chunk(**p.payload), fused_score=p.score)
                for p in res.points]

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count
