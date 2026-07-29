"""LLM factory — swaps between local Ollama and prod Groq via config.

The rest of the app only ever calls :func:`get_llm`; it never imports a provider
directly. Groq usage is wrapped with a client-side rate limiter plus retries so
the free tier's 429s are handled gracefully.
"""

from __future__ import annotations

from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from .config import Settings, get_settings


def _build_ollama(settings: Settings) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0,
    )


def _build_groq(settings: Settings) -> BaseChatModel:
    from langchain_groq import ChatGroq

    if not settings.groq_api_key:
        raise ValueError(
            "LLM_PROVIDER=groq but GROQ_API_KEY is empty. Set it in q1/.env."
        )

    # Client-side throttle: cap request rate so we stay under the free-tier
    # limit instead of relying purely on server 429s.
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=settings.groq_requests_per_second,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )

    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=settings.groq_max_retries,  # exponential backoff on 429/5xx
        rate_limiter=rate_limiter,
    )


@lru_cache
def get_llm() -> BaseChatModel:
    """Return the configured chat model (cached per process)."""
    settings = get_settings()
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        return _build_ollama(settings)
    if provider == "groq":
        return _build_groq(settings)

    raise ValueError(
        f"Unknown LLM_PROVIDER={settings.llm_provider!r}. Use 'ollama' or 'groq'."
    )
