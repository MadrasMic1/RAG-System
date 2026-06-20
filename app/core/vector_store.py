"""
Thin wrapper around the Qdrant client. Handles collection lifecycle, upserts,
and dense vector search. Kept separate from retrieval logic (hybrid fusion,
reranking) so the storage layer can be swapped without touching the pipeline.
"""
from __future__ import annotations

import logging
import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import get_settings

logger = logging.getLogger(__name__)


class VectorStore:
    _instance: "VectorStore | None" = None

    def __init__(self) -> None:
        settings = get_settings()
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        self.settings = settings

    @classmethod
    def get(cls) -> "VectorStore":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def ensure_collection(self, name: str, dim: int) -> None:
        existing = [c.name for c in self.client.get_collections().collections]
        if name in existing:
            return
        logger.info("Creating Qdrant collection '%s' (dim=%s)", name, dim)
        self.client.create_collection(
            collection_name=name,
            vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
        )

    def upsert(self, collection: str, vectors: list[list[float]], payloads: list[dict], ids: list[str] | None = None) -> None:
        ids = ids or [str(uuid.uuid4()) for _ in vectors]
        points = [
            qm.PointStruct(id=self._to_point_id(pid), vector=vec, payload=payload)
            for pid, vec, payload in zip(ids, vectors, payloads)
        ]
        self.client.upsert(collection_name=collection, points=points)

    def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int,
        score_threshold: float | None = None,
        filters: dict | None = None,
    ) -> list[qm.ScoredPoint]:
        qfilter = self._build_filter(filters) if filters else None
        return self.client.search(
            collection_name=collection,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=qfilter,
            with_payload=True,
        )

    def count(self, collection: str) -> int:
        try:
            return self.client.count(collection_name=collection, exact=True).count
        except Exception:
            return 0

    def delete_collection(self, collection: str) -> None:
        self.client.delete_collection(collection_name=collection)

    def healthy(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    @staticmethod
    def _build_filter(filters: dict) -> qm.Filter:
        conditions = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in filters.items()]
        return qm.Filter(must=conditions)

    @staticmethod
    def _to_point_id(pid: str) -> str:
        # Qdrant point IDs must be UUID or unsigned int; deterministically map
        # our short hash chunk_ids into a stable UUID so re-ingestion upserts
        # rather than duplicates.
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, pid))
