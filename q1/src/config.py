"""Central configuration, loaded from environment / .env.

Everything tunable lives here so the rest of the code stays declarative. The
only thing that changes between local and prod is ``LLM_PROVIDER`` — embeddings,
chunking and the vector store are identical in both environments.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo layout: <repo>/q1/src/config.py -> repo root is two parents up from q1/.
_Q1_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _Q1_DIR.parent


class Settings(BaseSettings):
    """Runtime settings resolved from the environment (see ``.env.example``)."""

    model_config = SettingsConfigDict(
        env_file=str(_Q1_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider selection ---
    llm_provider: str = Field(default="ollama")  # "ollama" | "groq"

    # Ollama (local)
    ollama_model: str = Field(default="llama3.1")
    ollama_base_url: str = Field(default="http://localhost:11434")

    # Groq (prod)
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")
    groq_requests_per_second: float = Field(default=0.5)
    groq_max_retries: int = Field(default=5)

    # --- Embeddings (open-source, both environments) ---
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")

    # --- Paths ---
    data_dir: Path = Field(default=_REPO_ROOT / "data")
    chroma_dir: Path = Field(default=_Q1_DIR / "chroma_db")

    # --- Chunking ---
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=150)

    # --- Retrieval / graph ---
    retriever_top_k: int = Field(default=4)
    max_grade_retries: int = Field(default=2)

    collection_name: str = "legal_docs"

    def resolved_data_dir(self) -> Path:
        return Path(self.data_dir).expanduser().resolve()

    def resolved_chroma_dir(self) -> Path:
        return Path(self.chroma_dir).expanduser().resolve()


@lru_cache
def get_settings() -> Settings:
    """Cached singleton so config is parsed once per process."""
    return Settings()
