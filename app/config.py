from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- API ---
    api_key: str = ""                      # empty = auth disabled (dev only)
    log_level: str = "INFO"

    # --- Qdrant ---
    qdrant_url: str = "http://qdrant:6333"  # ":memory:" for tests
    qdrant_api_key: str | None = None
    collection: str = "internal_docs"

    # --- Models (all ONNX via fastembed: no torch, small image) ---
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    model_cache_dir: str = "/models"

    # --- Chunking ---
    chunk_target_words: int = 220
    chunk_overlap_sentences: int = 2

    # --- Retrieval ---
    dense_prefetch: int = 50
    sparse_prefetch: int = 50
    fused_candidates: int = 30            # RRF output -> reranker input
    final_k: int = 8                      # reranked chunks sent to Claude
    min_rerank_score: float = -2.0        # abstain if best chunk below this (logit)

    # --- Generation ---
    anthropic_api_key: str = ""
    llm_model: str = "claude-sonnet-5-5"
    llm_max_tokens: int = 1500
    llm_timeout_s: float = 60.0

    # --- Citation verification ---
    # "none" | "crossencoder" (fast, weak proxy) | "llm" (slower, stronger)
    verify_mode: str = "crossencoder"
    verify_model: str = "claude-haiku-5-5"
    min_support_score: float = 0.0        # cross-encoder logit threshold


@lru_cache
def get_settings() -> Settings:
    return Settings()
