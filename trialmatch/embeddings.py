"""Embeddings via Azure AI Foundry (text-embedding-3-large)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from trialmatch.config import Settings
from trialmatch.llm import with_retries
from trialmatch.tracing import set_attributes, tracer

# text-embedding-3-large returns 3072 numbers by default; it can shorten them on request.
# 1024 keeps nearly all the quality at a third of the storage (same price per token).
DEFAULT_DIMENSIONS = 1024


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    total_tokens: int


@lru_cache(maxsize=2)
def _client(endpoint: str, api_key: str, api_version: str):
    from openai import AzureOpenAI

    return AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)


def embed(texts: list[str], settings: Settings, dimensions: int | None = None) -> EmbeddingResult:
    if not (settings.azure_openai_endpoint and settings.azure_openai_api_key):
        raise SystemExit("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY are not set.")
    client = _client(
        settings.azure_openai_endpoint,
        settings.azure_openai_api_key,
        settings.azure_openai_api_version,
    )
    kwargs = {"dimensions": dimensions} if dimensions else {}
    with tracer.start_as_current_span("embed"):
        set_attributes(model=settings.embedding_deployment, texts=len(texts))
        response = with_retries(
            lambda: client.embeddings.create(
                model=settings.embedding_deployment, input=texts, **kwargs
            )
        )
        set_attributes(input_tokens=response.usage.total_tokens)
    return EmbeddingResult(
        vectors=[item.embedding for item in response.data],
        total_tokens=response.usage.total_tokens,
    )


def embed_cached(texts: list[str], settings: Settings, cache, dimensions: int = DEFAULT_DIMENSIONS):
    """Embed texts, reusing cached vectors; only the missing ones are sent to Azure."""
    from trialmatch.cache import JsonCache

    keys = [
        JsonCache.key("embed", settings.embedding_deployment, str(dimensions), t) for t in texts
    ]
    vectors = [cache.get(k) for k in keys]
    missing = [i for i, v in enumerate(vectors) if v is None]
    for start in range(0, len(missing), 64):
        batch = missing[start : start + 64]
        result = embed([texts[i] for i in batch], settings, dimensions)
        for i, vector in zip(batch, result.vectors, strict=True):
            cache.set(keys[i], vector)
            vectors[i] = vector
    return vectors
