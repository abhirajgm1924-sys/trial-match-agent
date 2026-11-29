"""Embeddings via Azure AI Foundry (text-embedding-3-large)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from trialmatch.config import Settings
from trialmatch.llm import with_retries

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
    response = with_retries(
        lambda: client.embeddings.create(model=settings.embedding_deployment, input=texts, **kwargs)
    )
    return EmbeddingResult(
        vectors=[item.embedding for item in response.data],
        total_tokens=response.usage.total_tokens,
    )
