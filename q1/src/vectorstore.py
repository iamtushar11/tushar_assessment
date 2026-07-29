"""Chroma vector store access — a single persisted index shared by both flows.

Both the LangGraph pipeline and the DeepAgents agent retrieve from the same
collection, so documents are ingested once and reused everywhere.
"""

from __future__ import annotations

from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

from .config import get_settings
from .embeddings import get_embeddings


def get_vectorstore() -> Chroma:
    """Open (or create) the persistent Chroma collection."""
    settings = get_settings()
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.resolved_chroma_dir()),
    )


def get_retriever() -> VectorStoreRetriever:
    """Similarity retriever over the persisted collection."""
    settings = get_settings()
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.retriever_top_k},
    )


def index_is_populated() -> bool:
    """True if the collection already holds vectors (so ingest can be skipped)."""
    try:
        return get_vectorstore()._collection.count() > 0
    except Exception:
        return False
