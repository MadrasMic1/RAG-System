"""
Orchestrates a single query end-to-end:

  1. semantic cache lookup (cheap, skips everything below on hit)
  2. dense retrieval (Qdrant) + keyword retrieval (BM25), fused via
     Reciprocal Rank Fusion (RRF) for hybrid recall
  3. cross-encoder reranking of the fused candidate set for precision
  4. LLM generation grounded in the top reranked chunks
  5. write-through into the semantic cache
"""
from __future__ import annotations

import logging
import time

from app.config import get_settings
from app.core.bm25_index import BM25Index
from app.core.embeddings import EmbeddingModel
from app.core.llm import LLMClient
from app.core.reranker import Reranker
from app.core.semantic_cache import SemanticCache
from app.core.vector_store import VectorStore
from app.models.schemas import QueryResponse, SourceChunk

logger = logging.getLogger(__name__)


def _reciprocal_rank_fusion(
    dense_results: list[tuple[str, float, dict]],
    bm25_results: list[tuple[str, float, dict]],
    rrf_k: int,
    top_k: int,
) -> list[dict]:
    """
    Combine two ranked lists (id, score, payload) into one fused ranking.
    RRF only needs *rank position*, not raw scores, which sidesteps the
    problem of dense cosine scores and BM25 scores living on different scales.
    """
    fused_scores: dict[str, float] = {}
    payload_by_id: dict[str, dict] = {}
    dense_score_by_id: dict[str, float] = {}

    for rank, (cid, score, payload) in enumerate(dense_results):
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        payload_by_id[cid] = payload
        dense_score_by_id[cid] = score

    for rank, (cid, score, payload) in enumerate(bm25_results):
        fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        payload_by_id.setdefault(cid, payload)

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
    return [
        {
            "chunk_id": cid,
            "text": payload_by_id[cid]["text"],
            "source": payload_by_id[cid]["source"],
            "score": dense_score_by_id.get(cid, fused_scores[cid]),
        }
        for cid in ranked_ids
    ]


class RAGPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = VectorStore.get()
        self.embedder = EmbeddingModel.get()
        self.cache = SemanticCache.get()
        self.reranker = Reranker.get() if self.settings.rerank_enabled else None
        self.llm = LLMClient.get()
        self.bm25 = BM25Index.get()

    def ingest_chunks(self, chunks, collection: str | None = None) -> int:
        collection = collection or self.settings.collection_name
        self.store.ensure_collection(collection, self.embedder.dim)

        texts = [c.text for c in chunks]
        vectors = self.embedder.embed(texts, is_query=False)
        payloads = [
            {"chunk_id": c.chunk_id, "text": c.text, "source": c.source, "chunk_index": c.chunk_index, **c.metadata}
            for c in chunks
        ]
        ids = [c.chunk_id for c in chunks]

        self.store.upsert(collection, vectors.tolist(), payloads, ids)
        self.bm25.add_batch(ids, texts, payloads)
        return len(chunks)

    async def query(self, query: str, top_k: int | None, filters: dict | None, use_cache: bool) -> QueryResponse:
        start = time.perf_counter()
        top_k_final = top_k or self.settings.top_k_final

        if use_cache:
            cached = self.cache.lookup(query)
            if cached:
                latency_ms = (time.perf_counter() - start) * 1000
                return QueryResponse(
                    answer=cached["answer"],
                    sources=[SourceChunk(**s) for s in cached["sources"]],
                    cache_hit=True,
                    latency_ms=latency_ms,
                    retrieval_strategy="hybrid" if self.settings.hybrid_search_enabled else "dense",
                )

        candidates = self._retrieve(query, filters)

        if self.reranker and candidates:
            candidates = self.reranker.rerank(query, candidates, top_k_final)
        else:
            candidates = candidates[:top_k_final]

        answer = await self.llm.generate(query, candidates)

        sources = [
            SourceChunk(
                text=c["text"], source=c["source"], score=c["score"],
                rerank_score=c.get("rerank_score"), chunk_id=c["chunk_id"],
            )
            for c in candidates
        ]

        if use_cache:
            self.cache.store_result(query, answer, [s.model_dump() for s in sources])

        latency_ms = (time.perf_counter() - start) * 1000
        return QueryResponse(
            answer=answer,
            sources=sources,
            cache_hit=False,
            latency_ms=latency_ms,
            retrieval_strategy="hybrid" if self.settings.hybrid_search_enabled else "dense",
        )

    def _retrieve(self, query: str, filters: dict | None) -> list[dict]:
        query_vector = self.embedder.embed_one(query, is_query=True)
        dense_hits = self.store.search(
            collection=self.settings.collection_name,
            query_vector=query_vector.tolist(),
            top_k=self.settings.top_k_dense,
            filters=filters,
        )
        dense_results = [(h.payload["chunk_id"], h.score, h.payload) for h in dense_hits]

        if not self.settings.hybrid_search_enabled:
            return [
                {"chunk_id": cid, "text": p["text"], "source": p["source"], "score": s}
                for cid, s, p in dense_results
            ]

        bm25_results = self.bm25.search(query, self.settings.top_k_bm25)
        return _reciprocal_rank_fusion(
            dense_results, bm25_results, self.settings.rrf_k, self.settings.top_k_after_fusion
        )
