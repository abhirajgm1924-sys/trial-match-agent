"""Thin, provider-agnostic chat-model wrapper.

Only Gemini is wired up for now. Other providers would slot in behind the same functions,
so the rest of the code never imports a vendor SDK directly.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from pydantic import BaseModel

from trialmatch.config import Settings
from trialmatch.tracing import set_attributes, tracer

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

log = logging.getLogger(__name__)

# HTTP codes worth retrying: rate limit (429) and temporary server problems (5xx).
RETRYABLE_CODES = {429, 500, 502, 503, 504}


def http_status(exc: Exception) -> int | None:
    """HTTP status of an SDK error: OpenAI/Azure use `.status_code`, Gemini uses `.code`."""
    for attr in ("status_code", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    return None


# Errors with no HTTP reply at all: Wi-Fi drop, DNS failure, timeout, laptop waking up.
NETWORK_ERROR_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "ReadError",
    "WriteError",
    "RemoteProtocolError",
    "NetworkError",  # httpx base class for connection drops
    "TransportError",
}


def is_network_error(exc: BaseException) -> bool:
    """True for dropped/reset/timed-out connections, also when wrapped by an SDK error."""
    seen = 0
    while exc is not None and seen < 10:  # follow "raise X from Y" chains
        if isinstance(exc, ConnectionError | TimeoutError):
            return True
        if any(cls.__name__ in NETWORK_ERROR_NAMES for cls in type(exc).__mro__):
            return True
        exc, seen = exc.__cause__ or exc.__context__, seen + 1
    return False


def with_retries(call: Callable[[], R], attempts: int = 6, base_delay_s: float = 2.0) -> R:
    """Run `call`; on a temporary error wait 2, 4, 8, 16, 32 s (plus jitter) and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except Exception as exc:
            code = http_status(exc)
            retryable = code in RETRYABLE_CODES or is_network_error(exc)
            if not retryable or attempt == attempts:
                raise
            delay = base_delay_s * 2 ** (attempt - 1) + random.uniform(0, 1)
            log.warning(
                "model call failed (%s), retry %d/%d in %.0fs", code, attempt, attempts - 1, delay
            )
            set_attributes(retries=attempt)
            time.sleep(delay)
    raise AssertionError("unreachable")


@lru_cache(maxsize=4)
def _client_for_key(api_key: str):
    # Keep one client alive and reuse it. A client created and thrown away inside one
    # expression can be garbage-collected (and closed) while its request is still running.
    from google import genai

    return genai.Client(api_key=api_key)


def _gemini_client(settings: Settings):
    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set (see .env.example).")
    return _client_for_key(settings.gemini_api_key)


def generate_text(prompt: str, settings: Settings) -> str:
    if settings.chat_provider != "gemini":
        raise NotImplementedError(f"provider {settings.chat_provider!r} not wired up yet")
    from google.genai import types

    client = _gemini_client(settings)
    response = with_retries(
        lambda: client.models.generate_content(
            model=settings.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )
    )
    return response.text or ""


def generate_structured(prompt: str, schema: type[T], settings: Settings) -> T:
    """Ask the model for JSON that must match a pydantic schema, and validate it."""
    if settings.chat_provider != "gemini":
        raise NotImplementedError(f"provider {settings.chat_provider!r} not wired up yet")
    from google.genai import types

    client = _gemini_client(settings)
    with tracer.start_as_current_span("llm.generate"):
        set_attributes(model=settings.chat_model, schema=schema.__name__, prompt_chars=len(prompt))
        response = with_retries(
            lambda: client.models.generate_content(
                model=settings.chat_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
        )
        usage = response.usage_metadata
        if usage is not None:
            set_attributes(
                input_tokens=usage.prompt_token_count,
                output_tokens=(usage.candidates_token_count or 0)
                + (usage.thoughts_token_count or 0),
            )
        # Validate ourselves rather than trusting the SDK's parsing.
        return schema.model_validate_json(response.text or "")


def list_gemini_models(settings: Settings) -> list[str]:
    """Model IDs this API key can call with generateContent."""
    names = []
    for model in _gemini_client(settings).models.list():
        actions = model.supported_actions or []
        if "generateContent" in actions:
            names.append((model.name or "").removeprefix("models/"))
    return sorted(names)


# ---------- helpers shared by the scripts, the agent and the API ----------


class QuotaExhausted(Exception):
    """The provider's daily request limit is used up; cached work is kept, resume later."""


class RateLimiter:
    """At most `rpm` real model calls in any 60-second window (free tier: 15 RPM).

    Short bursts go through at once (a web request needs ~6 calls), long runs are paced.
    Thread-safe, so web requests running in parallel share one budget.
    """

    def __init__(self, rpm: float = 14, window_s: float = 60.0) -> None:
        self.rpm, self.window = int(rpm), window_s
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    def wait(self) -> None:
        if self.rpm <= 0:
            return
        with self.lock:
            while True:
                now = time.monotonic()
                while self.calls and now - self.calls[0] >= self.window:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    return
                time.sleep(self.window - (now - self.calls[0]) + 0.01)


def cached_structured(
    prompt: str,
    schema: type[T],
    settings: Settings,
    cache,
    version: str,
    limiter: RateLimiter | None = None,
    generate: Callable[[str, type[T], Settings], T] | None = None,
) -> tuple[T, bool]:
    """Structured call with an on-disk cache. Returns (answer, came_from_cache)."""
    from trialmatch.cache import JsonCache

    key = JsonCache.key(settings.chat_model, prompt, version)
    with tracer.start_as_current_span("llm.call"):
        stored = cache.get(key)
        set_attributes(
            model=settings.chat_model, schema=schema.__name__, cache_hit=stored is not None
        )
        if stored is not None:
            return schema.model_validate(stored), True
        if limiter is not None:
            limiter.wait()
        try:
            answer = (generate or generate_structured)(prompt, schema, settings)
        except Exception as exc:
            if http_status(exc) == 429:
                raise QuotaExhausted(str(exc)) from exc
            raise
        cache.set(key, answer.model_dump())
        return answer, False
