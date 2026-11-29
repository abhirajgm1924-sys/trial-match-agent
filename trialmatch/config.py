"""Settings from environment variables (.env locally, GitHub/Azure secrets in the cloud).

The chat model and the embedding model are configured separately, so either can be swapped
(Gemini, Azure, OpenAI, Anthropic, ...) without touching the rest of the code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

# Absolute paths, so tools started from another folder (e.g. by an MCP client) still find
# the .env file and the data.
REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", REPO_ROOT / "data"))
CACHE_DIR = DATA_DIR / "cache"


def azure_base_endpoint(value: str) -> str:
    """Accept either the base endpoint or the full 'Target URI' copied from Azure Foundry.

    'https://x.cognitiveservices.azure.com/openai/deployments/d/embeddings?api-version=...'
    becomes 'https://x.cognitiveservices.azure.com/'.
    """
    parsed = urlparse(value.strip())
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"not a URL: {value!r}")
    return f"{parsed.scheme}://{parsed.netloc}/"


@dataclass(frozen=True)
class Settings:
    # Chat model (default: Gemini free tier)
    chat_provider: str
    chat_model: str
    gemini_api_key: str | None
    # Embeddings (default: Azure AI Foundry)
    azure_openai_endpoint: str | None
    azure_openai_api_key: str | None
    azure_openai_api_version: str
    embedding_deployment: str


def get_settings() -> Settings:
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    return Settings(
        chat_provider=os.getenv("CHAT_PROVIDER", "gemini"),
        chat_model=os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
        azure_openai_endpoint=azure_base_endpoint(endpoint) if endpoint else None,
        azure_openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        embedding_deployment=os.getenv("EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
    )
