from __future__ import annotations

from functools import lru_cache

from langchain_core.embeddings import Embeddings

from .config import get_settings


@lru_cache
def get_embeddings() -> Embeddings:
    """Return the configured HuggingFace embedding model (cached per process)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    settings = get_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )
