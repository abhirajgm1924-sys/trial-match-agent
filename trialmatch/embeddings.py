"""Embeddings via Azure AI Foundry (text-embedding-3-large)."""

from __future__ import annotations

from dataclasses import dataclass

from trialmatch.config import Settings


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    total_tokens: int


def embed(texts: list[str], settings: Settings) -> EmbeddingResult:
    if not (settings.azure_openai_endpoint and settings.azure_openai_api_key):
        raise SystemExit("AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY are not set.")
    from openai import AzureOpenAI

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
    response = client.embeddings.create(model=settings.embedding_deployment, input=texts)
    return EmbeddingResult(
        vectors=[item.embedding for item in response.data],
        total_tokens=response.usage.total_tokens,
    )
