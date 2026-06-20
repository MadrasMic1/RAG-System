from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.deps import require_api_key
from app.config import get_settings
from app.core.llm import LLMClient
from app.core.semantic_cache import SemanticCache
from app.core.vector_store import VectorStore
from app.models.schemas import CacheStats, HealthResponse

router = APIRouter(tags=["admin"])


@router.get("/health", response_model=HealthResponse)
async def health():
    settings = get_settings()
    store = VectorStore.get()
    llm = LLMClient.get()
    return HealthResponse(
        status="ok",
        qdrant_connected=store.healthy(),
        llm_reachable=await llm.reachable(),
        embedding_model=settings.embedding_model_name,
        reranker_model=settings.reranker_model_name,
        llm_model=settings.ollama_model,
    )


@router.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/cache/stats", response_model=CacheStats, dependencies=[Depends(require_api_key)])
async def cache_stats():
    return SemanticCache.get().stats()


@router.delete("/cache", dependencies=[Depends(require_api_key)])
async def clear_cache():
    SemanticCache.get().clear()
    return {"status": "cleared"}
