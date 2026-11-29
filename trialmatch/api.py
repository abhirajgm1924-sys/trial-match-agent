"""Web API and demo page for the trial-matching agent.

    uvicorn trialmatch.api:app --port 8000          # local
    docker run -p 8000:8000 --env-file .env trial-match-agent

GET  /            demo page
POST /api/match   {note, location, k} → ranked trials with reasons (live ClinicalTrials.gov)
GET  /health      liveness probe

The free Gemini tier allows ~500 calls a day, so the public demo is protected by a daily
request budget and a per-visitor limit. Research demo on synthetic data only.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from trialmatch.agent import AgentTools, run_agent
from trialmatch.cache import JsonCache
from trialmatch.config import get_settings
from trialmatch.llm import QuotaExhausted, RateLimiter
from trialmatch.schemas import CheckResult, MatchResult

STATIC = Path(__file__).parent / "static"
MAX_K = 5


class MatchRequest(BaseModel):
    note: str = Field(min_length=30, max_length=4000, description="Synthetic patient note")
    location: str | None = Field(default=None, max_length=40, description="Country, optional")
    k: int = Field(default=5, ge=1, le=MAX_K)


class Budget:
    """Daily request cap for the whole app plus a sliding-window limit per visitor."""

    def __init__(self, per_day: int, per_visitor: int, window_s: float) -> None:
        self.per_day, self.per_visitor, self.window = per_day, per_visitor, window_s
        self.day, self.used = date.today(), 0
        self.visits: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def take(self, visitor: str) -> str | None:
        """Reserve one request; return a reason if it must be refused."""
        with self.lock:
            if date.today() != self.day:
                self.day, self.used = date.today(), 0
            now, recent = time.monotonic(), self.visits[visitor]
            while recent and now - recent[0] >= self.window:
                recent.popleft()
            if self.used >= self.per_day:
                return "The demo's daily limit is reached (free model tier). Please try tomorrow."
            if len(recent) >= self.per_visitor:
                return "Too many requests from you in a short time. Please wait a few minutes."
            self.used += 1
            recent.append(now)
            return None


def default_tools_factory() -> Callable[[str | None], AgentTools]:
    from trialmatch.tools import make_tools

    settings, cache, limiter = get_settings(), JsonCache(), RateLimiter(14)

    def factory(location: str | None) -> AgentTools:
        return make_tools(settings, live=True, location=location, cache=cache, limiter=limiter)

    return factory


def create_app(
    tools_factory: Callable[[str | None], AgentTools] | None = None,
    budget: Budget | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Clinical-trial matching agent",
        description="Research demo on synthetic data. Not medical advice.",
        version="0.8.0",
    )
    state: dict = {"factory": tools_factory}
    budget = budget or Budget(
        per_day=int(os.getenv("MAX_REQUESTS_PER_DAY", "60")),
        per_visitor=int(os.getenv("MAX_REQUESTS_PER_VISITOR", "5")),
        window_s=600,
    )

    def factory() -> Callable[[str | None], AgentTools]:
        if state["factory"] is None:
            state["factory"] = default_tools_factory()
        return state["factory"]

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/api/match", response_model=MatchResult)
    def match(req: MatchRequest, request: Request) -> MatchResult:
        forwarded = request.headers.get("x-forwarded-for", "")
        visitor = forwarded.split(",")[0].strip() or (
            request.client.host if request.client else "?"
        )
        refused = budget.take(visitor)
        if refused:
            raise HTTPException(status_code=429, detail=refused)
        location = (req.location or "").strip() or None
        try:
            state_ = run_agent(factory()(location), req.note, req.k)
        except QuotaExhausted as exc:
            raise HTTPException(503, "The free model quota is used up for today.") from exc
        except Exception as exc:  # network trouble with ClinicalTrials.gov or the model
            raise HTTPException(502, f"Upstream service problem: {type(exc).__name__}") from exc
        fields = set(CheckResult.model_fields)
        return MatchResult(
            likely_conditions=state_["profile"]["likely_conditions"],
            search_query=state_["profile"]["search_query"],
            steps=state_["log"],
            results=[CheckResult(**{f: r[f] for f in fields}) for r in state_["results"]],
        )

    return app


app = create_app()
