from __future__ import annotations

import logging

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import require_api_key
from app.models.schemas import QueryRequest, QueryResponse
from app.services.rag_pipeline import RAGPipeline
from app.utils.metrics import QUERY_COUNT, QUERY_LATENCY

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/query", tags=["query"], dependencies=[Depends(require_api_key)])


@router.post("", response_model=QueryResponse)
async def query(payload: QueryRequest):
    pipeline = RAGPipeline()
    with QUERY_LATENCY.time():
        result = await pipeline.query(
            query=payload.query, top_k=payload.top_k, filters=payload.filters, use_cache=payload.use_cache,
        )
    QUERY_COUNT.labels(cache_hit=str(result.cache_hit)).inc()
    return result


@router.post("/stream")
async def query_stream(payload: QueryRequest):
    """
    Streams the answer token-by-token. Note: cache hits and reranked sources
    are not compatible with token streaming, so this path always does a live
    generation and only writes to the cache afterward (not reads from it).
    """
    pipeline = RAGPipeline()
    candidates = pipeline._retrieve(payload.query, payload.filters)
    top_k = payload.top_k or pipeline.settings.top_k_final
    if pipeline.reranker and candidates:
        candidates = pipeline.reranker.rerank(payload.query, candidates, top_k)
    else:
        candidates = candidates[:top_k]

    async def event_generator():
        full_answer = []
        async for token in pipeline.llm.generate_stream(payload.query, candidates):
            full_answer.append(token)
            yield token
        if payload.use_cache:
            pipeline.cache.store_result(payload.query, "".join(full_answer), [
                {
                    "text": c["text"], "source": c["source"], "score": c["score"],
                    "rerank_score": c.get("rerank_score"), "chunk_id": c["chunk_id"],
                }
                for c in candidates
            ])

    return StreamingResponse(event_generator(), media_type="text/plain")
