"""Embedding factory — a small open-source HuggingFace model.

Embeddings run locally in every environment (no API, no rate limits), which also
keeps the Chroma index consistent regardless of which generation LLM is active.
"""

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
