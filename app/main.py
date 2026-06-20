from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import routes_admin, routes_ingest, routes_query
from app.config import get_settings
from app.core.bm25_index import BM25Index
from app.core.embeddings import EmbeddingModel
from app.core.reranker import Reranker
from app.core.vector_store import VectorStore
from app.utils.logging_config import configure_logging, new_request_id, request_id_var

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Starting up — preloading models (this can take a moment on first run)")

    # Loading these eagerly at startup (rather than lazily on first request)
    # avoids a slow, confusing first request in production and fails fast if
    # a model can't be downloaded/loaded.
    embedder = EmbeddingModel.get()
    VectorStore.get().ensure_collection(settings.collection_name, embedder.dim)
    if settings.rerank_enabled:
        Reranker.get()
    BM25Index.get()

    logger.info("Startup complete")
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Production RAG System",
    description="RAG with hybrid retrieval, cross-encoder reranking, and semantic caching — local/open-source models throughout.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this for production deployments
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    rid = request.headers.get("x-request-id", new_request_id())
    token = request_id_var.set(rid)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = rid
    logger.info("%s %s -> %s (%.1fms)", request.method, request.url.path, response.status_code, duration_ms)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error", "request_id": request_id_var.get()})


app.include_router(routes_ingest.router)
app.include_router(routes_query.router)
app.include_router(routes_admin.router)


@app.get("/")
async def root():
    return {"service": "rag-system", "docs": "/docs"}
