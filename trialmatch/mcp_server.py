"""MCP server: the trial-matching tools for any MCP client (Claude Desktop, VS Code, Cursor).

    python -m trialmatch.mcp_server          # speaks MCP over stdin/stdout

Tools
  understand_patient   note → likely diagnoses, key findings, search line
  search_trials        note → candidate trials (benchmark index or live ClinicalTrials.gov)
  check_eligibility    note + NCT ID → eligible / excluded / not relevant, with reasons
  match_trials         note → the full agent: search, check every trial, rank, review flags
Resource
  trial://{nct_id}     trial details and its numbered eligibility rules

Research demo on synthetic data. Not medical advice, not for clinical practice.
"""

from __future__ import annotations

import json
from functools import cached_property
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from trialmatch.agent import AgentTools, assess_candidate, run_agent
from trialmatch.cache import JsonCache
from trialmatch.config import get_settings
from trialmatch.ctgov import CtGovClient
from trialmatch.llm import QuotaExhausted, RateLimiter
from trialmatch.query import PatientProfile
from trialmatch.tools import BenchmarkSearch, LiveSearch, make_check, make_understand

DISCLAIMER = "Research demo on synthetic data. Not medical advice, not for clinical practice."
Source = Literal["benchmark", "live"]


class TrialSummary(BaseModel):
    nct_id: str
    title: str
    conditions: list[str]
    url: str


class SearchResult(BaseModel):
    likely_conditions: list[str]
    trials: list[TrialSummary]


class CheckResult(BaseModel):
    nct_id: str
    title: str
    label: Literal["eligible", "excluded", "not_relevant"]
    needs_review: bool = Field(description="True when a human should confirm the decision")
    why: str
    violated_rules: list[str]
    rules_unknown: int
    rules_checked: int
    url: str


class MatchResult(BaseModel):
    likely_conditions: list[str]
    search_query: str
    steps: list[str]
    results: list[CheckResult] = Field(description="Ranked: eligible first, then excluded")
    disclaimer: str = DISCLAIMER


class TrialService:
    """Real tools, created on first use (the benchmark index takes a few seconds to load)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.cache = JsonCache()
        self.limiter = RateLimiter(14)
        self.understand = make_understand(self.settings, self.cache, self.limiter)
        self.check = make_check(self.settings, self.cache, self.limiter)

    @cached_property
    def benchmark(self) -> BenchmarkSearch:
        return BenchmarkSearch(self.settings, self.cache, mode="hybrid")

    def tools(self, source: Source, location: str | None) -> AgentTools:
        search = self.benchmark if source == "benchmark" else LiveSearch(location)
        return AgentTools(understand=self.understand, search=search, check=self.check)

    def trial(self, nct_id: str) -> dict[str, Any]:
        """Trial with its rules: from the benchmark data if present, else live from CT.gov."""
        nct_id = nct_id.strip().upper()
        try:
            if nct_id in self.benchmark.trials:
                return {
                    **self.benchmark.trials[nct_id],
                    "rules": self.benchmark.rules.get(nct_id, []),
                }
        except FileNotFoundError:
            pass  # benchmark data not built on this machine: fall back to the live API
        return LiveSearch._convert(CtGovClient().get_study(nct_id))


def _summary(trial: dict[str, Any]) -> TrialSummary:
    conditions = trial.get("conditions")
    return TrialSummary(
        nct_id=trial["nct_id"],
        title=trial.get("brief_title", ""),
        conditions=[str(c) for c in conditions] if conditions is not None else [],
        url=f"https://clinicaltrials.gov/study/{trial['nct_id']}",
    )


def _jsonable(value: Any) -> Any:
    """Parquet gives numpy arrays and NaN; make them plain JSON."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, float) and value != value:
        return None
    return value


def create_server(service: Any | None = None) -> MCPServer:
    state: dict[str, Any] = {"service": service}

    def svc():
        if state["service"] is None:
            state["service"] = TrialService()
        return state["service"]

    server = MCPServer(
        "trial-match",
        instructions=(
            "Find clinical trials a synthetic patient may qualify for and check eligibility "
            "rule by rule. Call match_trials for the full workflow. " + DISCLAIMER
        ),
    )
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=True)

    def guarded(call):
        try:
            return call()
        except QuotaExhausted as exc:
            raise ToolError("The model's daily free quota is used up. Try again tomorrow.") from exc

    @server.tool(annotations=read_only)
    def understand_patient(note: str) -> PatientProfile:
        """Turn a free-text patient note into likely diagnoses, key findings and a search line."""
        return guarded(lambda: svc().understand(note))

    @server.tool(annotations=read_only)
    def search_trials(
        note: str, source: Source = "benchmark", location: str | None = None, k: int = 10
    ) -> SearchResult:
        """Find candidate trials for a patient note.

        source="benchmark" searches 26,585 trials from the TREC 2022 benchmark (scored setting);
        source="live" searches recruiting trials on ClinicalTrials.gov, optionally in a country.
        """
        k = max(1, min(k, 20))

        def run() -> SearchResult:
            profile = svc().understand(note)
            trials = svc().tools(source, location).search(profile, note, k)
            return SearchResult(
                likely_conditions=profile.likely_conditions, trials=[_summary(t) for t in trials]
            )

        return guarded(run)

    @server.tool(annotations=read_only)
    def check_eligibility(note: str, nct_id: str) -> CheckResult:
        """Check one trial's eligibility rules against a patient note, with reasons."""

        def run() -> CheckResult:
            try:
                trial = svc().trial(nct_id)
            except Exception as exc:
                raise ToolError(f"Trial {nct_id} not found.") from exc
            profile = svc().understand(note)
            tools = AgentTools(understand=svc().understand, search=lambda *a: [], check=svc().check)
            result = assess_candidate(note, profile, trial, tools)
            return CheckResult(**result)

        return guarded(run)

    @server.tool(annotations=read_only)
    def match_trials(
        note: str, source: Source = "benchmark", location: str | None = None, k: int = 5
    ) -> MatchResult:
        """Full agent: understand the note, search, check every trial, rank, flag for review.

        Each new trial costs one model call, so keep k small (default 5, max 10).
        """
        k = max(1, min(k, 10))

        def run() -> MatchResult:
            state = run_agent(svc().tools(source, location), note, k)
            fields = set(CheckResult.model_fields)
            return MatchResult(
                likely_conditions=state["profile"]["likely_conditions"],
                search_query=state["profile"]["search_query"],
                steps=state["log"],
                results=[CheckResult(**{f: r[f] for f in fields}) for r in state["results"]],
            )

        return guarded(run)

    @server.resource("trial://{nct_id}", mime_type="application/json")
    def trial_resource(nct_id: str) -> str:
        """Trial details with numbered eligibility rules."""
        trial = svc().trial(nct_id)
        rules = [
            {"number": n, "kind": r["kind"], "text": r["text"]}
            for n, r in enumerate(trial.get("rules", []), start=1)
        ]
        details = {k: _jsonable(v) for k, v in trial.items() if k != "rules"}
        return json.dumps({**details, "rules": rules}, ensure_ascii=False, default=str)

    return server


def main() -> None:
    import logging

    from trialmatch.tracing import setup_tracing

    logging.basicConfig(level=logging.WARNING)  # logs go to stderr; stdout is the MCP channel
    setup_tracing("mcp")
    create_server().run("stdio")


if __name__ == "__main__":
    main()
