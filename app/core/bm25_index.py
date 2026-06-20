"""
Lightweight BM25 keyword index, persisted to disk as a pickle. This complements
dense vector search to catch exact-term/keyword matches (IDs, acronyms, rare
nouns) that embeddings sometimes blur over.

Note on scale: an in-memory BM25 index is fine up to roughly hundreds of
thousands of chunks. Beyond that, swap this for Qdrant's native sparse-vector
support so both retrieval paths live in the same store.
"""
from __future__ import annotations

import logging
import os
import pickle
import re
import threading

from rank_bm25 import BM25Okapi

from app.config import get_settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    _instance: "BM25Index | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.settings = get_settings()
        self.corpus_ids: list[str] = []
        self.corpus_texts: list[str] = []
        self.corpus_payloads: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    @classmethod
    def get(cls) -> "BM25Index":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def add(self, chunk_id: str, text: str, payload: dict) -> None:
        self.corpus_ids.append(chunk_id)
        self.corpus_texts.append(text)
        self.corpus_payloads.append(payload)
        self._rebuild()
        self._persist()

    def add_batch(self, chunk_ids: list[str], texts: list[str], payloads: list[dict]) -> None:
        self.corpus_ids.extend(chunk_ids)
        self.corpus_texts.extend(texts)
        self.corpus_payloads.extend(payloads)
        self._rebuild()
        self._persist()

    def search(self, query: str, top_k: int) -> list[tuple[str, float, dict]]:
        if self._bm25 is None or not self.corpus_ids:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [(self.corpus_ids[i], float(scores[i]), self.corpus_payloads[i]) for i in ranked if scores[i] > 0]

    def _rebuild(self) -> None:
        tokenized = [_tokenize(t) for t in self.corpus_texts]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def _persist(self) -> None:
        path = self.settings.bm25_index_path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {"ids": self.corpus_ids, "texts": self.corpus_texts, "payloads": self.corpus_payloads}, f
            )

    def _load(self) -> None:
        path = self.settings.bm25_index_path
        if not os.path.exists(path):
            return
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            self.corpus_ids = data["ids"]
            self.corpus_texts = data["texts"]
            self.corpus_payloads = data["payloads"]
            self._rebuild()
            logger.info("Loaded BM25 index with %s chunks", len(self.corpus_ids))
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to load BM25 index, starting fresh: %s", e)
