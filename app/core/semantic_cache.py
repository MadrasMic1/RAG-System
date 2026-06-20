"""
Semantic cache: instead of exact-string cache keys, we cache on *meaning*.
A new query is embedded and compared against previously-answered queries
stored in a dedicated Qdrant collection; if cosine similarity clears the
threshold and the entry hasn't expired, we return the cached answer instead
of re-running retrieval + reranking + generation.

This is the single highest-leverage optimization for RAG cost/latency in
production, since support/FAQ-style traffic is heavily repetitive in intent
even when phrased differently.
"""
from __future__ import annotations

import logging
import time
import uuid

from app.config import get_settings
from app.core.embeddings import EmbeddingModel
from app.core.vector_store import VectorStore

logger = logging.getLogger(__name__)


class SemanticCache:
    _instance: "SemanticCache | None" = None

    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = VectorStore.get()
        self.embedder = EmbeddingModel.get()
        self.store.ensure_collection(self.settings.cache_collection_name, self.embedder.dim)
        self.hits = 0
        self.misses = 0

    @classmethod
    def get(cls) -> "SemanticCache":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def lookup(self, query: str) -> dict | None:
        if not self.settings.semantic_cache_enabled:
            return None
        vector = self.embedder.embed_one(query, is_query=True)
        results = self.store.search(
            collection=self.settings.cache_collection_name,
            query_vector=vector.tolist(),
            top_k=1,
            score_threshold=self.settings.cache_similarity_threshold,
        )
        if not results:
            self.misses += 1
            return None

        top = results[0]
        cached_at = top.payload.get("cached_at", 0)
        if time.time() - cached_at > self.settings.cache_ttl_seconds:
            self.misses += 1
            return None

        self.hits += 1
        logger.info("Semantic cache HIT (similarity=%.4f) for query: %s", top.score, query[:80])
        return {
            "answer": top.payload["answer"],
            "sources": top.payload.get("sources", []),
            "similarity": top.score,
        }

    def store_result(self, query: str, answer: str, sources: list[dict]) -> None:
        if not self.settings.semantic_cache_enabled:
            return
        vector = self.embedder.embed_one(query, is_query=True)
        self.store.upsert(
            collection=self.settings.cache_collection_name,
            vectors=[vector.tolist()],
            payloads=[{
                "query": query,
                "answer": answer,
                "sources": sources,
                "cached_at": time.time(),
            }],
            ids=[str(uuid.uuid4())],
        )

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
            "entries": self.store.count(self.settings.cache_collection_name),
        }

    def clear(self) -> None:
        self.store.delete_collection(self.settings.cache_collection_name)
        self.store.ensure_collection(self.settings.cache_collection_name, self.embedder.dim)
        self.hits = 0
        self.misses = 0
