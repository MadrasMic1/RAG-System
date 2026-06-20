"""
Local, open-source embedding model wrapper (sentence-transformers).
Loaded once as a singleton and reused across requests — model loading is the
expensive part, so the FastAPI app loads this at startup, not per-request.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    _instance: "EmbeddingModel | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        settings = get_settings()
        logger.info("Loading embedding model %s on %s", settings.embedding_model_name, settings.embedding_device)
        self.model = SentenceTransformer(settings.embedding_model_name, device=settings.embedding_device)
        self.dim = self.model.get_sentence_embedding_dimension()
        if self.dim != settings.embedding_dim:
            logger.warning(
                "Configured embedding_dim=%s does not match model dim=%s. "
                "Update EMBEDDING_DIM in your .env to avoid Qdrant collection mismatches.",
                settings.embedding_dim, self.dim,
            )

    @classmethod
    def get(cls) -> "EmbeddingModel":
        # double-checked locking so concurrent startup tasks don't load the model twice
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """
        Embed a batch of texts. BGE-family models recommend a special instruction
        prefix for queries (not for documents) to improve retrieval quality.
        """
        if is_query and "bge" in get_settings().embedding_model_name.lower():
            texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,  # cosine similarity == dot product after normalization
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors

    def embed_one(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.embed([text], is_query=is_query)[0]
