"""Result types shared by the MCP server and the web API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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
