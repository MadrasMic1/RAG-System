"""Request/response contracts for the API layer."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw text to ingest")
    source: str = Field(..., description="Logical name/id for this document, e.g. filename")
    metadata: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    source: str
    chunks_created: int
    collection: str


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, description="Override final top-k chunks sent to the LLM")
    filters: dict | None = Field(default=None, description="Qdrant payload filters, e.g. {\"source\": \"handbook.pdf\"}")
    use_cache: bool = True
    stream: bool = False


class SourceChunk(BaseModel):
    text: str
    source: str
    score: float
    rerank_score: float | None = None
    chunk_id: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    cache_hit: bool
    latency_ms: float
    retrieval_strategy: Literal["dense", "hybrid"]


class CacheStats(BaseModel):
    hits: int
    misses: int
    hit_rate: float
    entries: int


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    llm_reachable: bool
    embedding_model: str
    reranker_model: str
    llm_model: str
