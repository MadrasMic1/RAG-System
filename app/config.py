"""
Centralized configuration. All tunables are environment-variable driven so the
same image can be promoted across dev/staging/prod without code changes.
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Service ---
    app_name: str = "rag-system"
    environment: str = "development"  # development | staging | production
    log_level: str = "INFO"
    api_key: str | None = None  # if set, required via X-API-Key header on protected routes

    # --- Qdrant (vector store) ---
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection_name: str = "documents"
    cache_collection_name: str = "semantic_cache"

    # --- Embeddings (local, open-source via sentence-transformers) ---
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384  # must match the embedding model's output dim
    embedding_device: str = "cpu"  # "cuda" if a GPU is available

    # --- Reranker (local cross-encoder) ---
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_device: str = "cpu"
    rerank_enabled: bool = True

    # --- LLM (local, via Ollama) ---
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    llm_timeout_seconds: float = 120.0
    llm_max_retries: int = 3

    # --- Chunking ---
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Retrieval ---
    top_k_dense: int = 20         # candidates pulled from Qdrant dense search
    top_k_bm25: int = 20          # candidates pulled from BM25 keyword search
    top_k_after_fusion: int = 10  # candidates kept after reciprocal rank fusion
    top_k_final: int = 4          # final chunks sent to the LLM after reranking
    hybrid_search_enabled: bool = True
    rrf_k: int = 60               # reciprocal rank fusion constant

    # --- Semantic cache ---
    semantic_cache_enabled: bool = True
    cache_similarity_threshold: float = 0.92  # cosine similarity required for a cache hit
    cache_ttl_seconds: int = 60 * 60 * 24  # 24h

    # --- BM25 index persistence ---
    bm25_index_path: str = "data/bm25_index.pkl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
