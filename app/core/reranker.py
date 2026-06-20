"""
Cross-encoder reranker. Dense/BM25 retrieval is optimized for recall over a
large corpus; the cross-encoder is slower but scores (query, chunk) pairs
jointly, giving much better precision on the smaller candidate set before
those chunks get spent as LLM context.
"""
from __future__ import annotations

import logging
import threading

from sentence_transformers import CrossEncoder

from app.config import get_settings

logger = logging.getLogger(__name__)


class Reranker:
    _instance: "Reranker | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        settings = get_settings()
        logger.info("Loading reranker model %s on %s", settings.reranker_model_name, settings.reranker_device)
        self.model = CrossEncoder(settings.reranker_model_name, device=settings.reranker_device)

    @classmethod
    def get(cls) -> "Reranker":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """
        candidates: list of dicts each containing at least a "text" key.
        Returns the same dicts, sorted desc by a new "rerank_score" key, truncated to top_k.
        """
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.model.predict(pairs)
        for c, s in zip(candidates, scores):
            c["rerank_score"] = float(s)
        candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        return candidates[:top_k]
