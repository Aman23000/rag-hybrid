from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from anthropic import Anthropic
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from qdrant_client import QdrantClient

from app.config import Settings, get_settings
from app.generate import Generator
from app.ingest.loaders import SUPPORTED
from app.models import FastEmbedBM25, FastEmbedCrossEncoder, FastEmbedDense
from app.pipeline import RAGPipeline
from app.schemas import IngestResult, QueryRequest, QueryResponse, RetrieveResponse
from app.store import HybridStore

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def build_pipeline(s: Settings) -> RAGPipeline:
    client = QdrantClient(location=":memory:") if s.qdrant_url == ":memory:" \
        else QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=30)
    dense = FastEmbedDense(s.dense_model, s.model_cache_dir)
    sparse = FastEmbedBM25(s.sparse_model, s.model_cache_dir)
    reranker = FastEmbedCrossEncoder(s.rerank_model, s.model_cache_dir)
    store = HybridStore(client, s.collection, dense, sparse)
    gen = Generator(Anthropic(api_key=s.anthropic_api_key, timeout=s.llm_timeout_s,
                              max_retries=3),
                    s.llm_model, s.llm_max_tokens, s.verify_mode, s.verify_model,
                    reranker, s.min_support_score)
    return RAGPipeline(s, store, reranker, gen)


def create_app(pipeline: RAGPipeline | None = None, settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()
    logging.basicConfig(level=s.log_level,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipeline = pipeline or build_pipeline(s)
        yield

    app = FastAPI(title="Internal Docs RAG", version="1.0.0", lifespan=lifespan)

    def auth(x_api_key: str = Header(default="")):
        if s.api_key and not secrets.compare_digest(x_api_key, s.api_key):
            raise HTTPException(401, "invalid API key")

    def user_groups(x_user_groups: str = Header(default="")) -> list[str]:
        # In production this must come from your auth layer (verified JWT claims
        # or an SSO-terminating gateway), never from a client-supplied header.
        return [g.strip() for g in x_user_groups.split(",") if g.strip()]

    def pipe() -> RAGPipeline:
        return app.state.pipeline

    @app.get("/health")
    def health(p: RAGPipeline = Depends(pipe)):
        return {"status": "ok", "chunks": p.store.count()}

    @app.post("/ingest", response_model=IngestResult, dependencies=[Depends(auth)])
    def ingest(file: UploadFile = File(...), source: str | None = Form(None),
               acl: str = Form("public"), p: RAGPipeline = Depends(pipe)):
        name = file.filename or "upload.txt"
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"supported types: {sorted(SUPPORTED)}")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "file too large")
        groups = [g.strip() for g in acl.split(",") if g.strip()] or ["public"]
        return p.ingest(name, data, source=source, acl=groups)

    @app.delete("/documents/{doc_id}", dependencies=[Depends(auth)])
    def delete(doc_id: str, p: RAGPipeline = Depends(pipe)):
        p.store.delete_doc(doc_id)
        return {"deleted": doc_id}

    @app.post("/retrieve", response_model=RetrieveResponse, dependencies=[Depends(auth)])
    def retrieve(req: QueryRequest, groups: list[str] = Depends(user_groups),
                 p: RAGPipeline = Depends(pipe)):
        # Search + rerank only; works without an Anthropic API key.
        return p.retrieve(req, groups)

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(auth)])
    def query(req: QueryRequest, groups: list[str] = Depends(user_groups),
              p: RAGPipeline = Depends(pipe)):
        # Sync def: FastAPI runs it in a threadpool, so CPU-bound embedding and
        # reranking don't block the event loop.
        return p.query(req, groups)

    return app


app = create_app()
