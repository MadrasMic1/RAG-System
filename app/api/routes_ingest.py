from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import require_api_key
from app.core.chunking import chunk_text
from app.core.document_loader import load_document
from app.models.schemas import IngestResponse, IngestTextRequest
from app.services.rag_pipeline import RAGPipeline
from app.utils.metrics import INGEST_COUNT

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingest"], dependencies=[Depends(require_api_key)])


def get_pipeline() -> RAGPipeline:
    # imported lazily inside the function (rather than at module import time)
    # so model loading happens after app startup logging is configured
    return RAGPipeline()


@router.post("/text", response_model=IngestResponse)
async def ingest_text(payload: IngestTextRequest):
    chunks = chunk_text(payload.text, source=payload.source, metadata=payload.metadata)
    if not chunks:
        raise HTTPException(status_code=400, detail="No content to ingest after chunking")
    pipeline = get_pipeline()
    n = pipeline.ingest_chunks(chunks)
    INGEST_COUNT.inc(n)
    return IngestResponse(source=payload.source, chunks_created=n, collection=pipeline.settings.collection_name)


@router.post("/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...), source: str | None = Form(default=None)):
    content = await file.read()
    try:
        text = load_document(file.filename, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    chunks = chunk_text(text, source=source or file.filename, metadata={"filename": file.filename})
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable content in file")

    pipeline = get_pipeline()
    n = pipeline.ingest_chunks(chunks)
    INGEST_COUNT.inc(n)
    return IngestResponse(source=source or file.filename, chunks_created=n, collection=pipeline.settings.collection_name)
