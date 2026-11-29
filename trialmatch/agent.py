"""The trial-matching agent as a LangGraph workflow.

    understand ─► retrieve ─► check ─► rank
    (patient note   (dense search over the     (age/sex in code,   (eligible first,
     → diagnoses     judged benchmark trials,    rules by the LLM)   uncertain ones
     + query)        or live ClinicalTrials.gov)                     flagged for review)

The graph only wires the steps together; each step is a plain function with its tools
passed in, so tests run it with fakes and no network.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from trialmatch.eligibility import TrialAssessment, final_label, structured_check
from trialmatch.patient import extract_age, extract_sex
from trialmatch.query import PatientProfile
from trialmatch.tracing import set_attributes, tracer

LABEL_ORDER = {"eligible": 0, "excluded": 1, "not_relevant": 2}
REVIEW_UNKNOWN_SHARE = 0.5  # "eligible" but half the rules unknown → a human should look


class AgentState(TypedDict, total=False):
    patient: str
    k: int
    profile: dict[str, Any]
    candidates: list[dict[str, Any]]
    results: list[dict[str, Any]]
    log: Annotated[list[str], operator.add]  # each step appends a line


@dataclass
class AgentTools:
    understand: Callable[[str], PatientProfile]
    search: Callable[[PatientProfile, str, int], list[dict[str, Any]]]  # trials incl. "rules"
    check: Callable[[str, dict[str, Any]], TrialAssessment | None]


def assess_candidate(
    patient: str, profile: PatientProfile, trial: dict[str, Any], tools: AgentTools
) -> dict[str, Any]:
    """Run the two-layer eligibility check for one trial and describe the outcome."""
    age = extract_age(patient) or profile.age
    sex = extract_sex(patient) or (profile.sex if profile.sex != "unknown" else None)
    reason = structured_check(age, sex, trial)
    assessment = None if reason else tools.check(patient, trial)
    label = final_label(assessment, reason)
    rules = trial.get("rules", [])
    verdicts = assessment.rules if assessment else []
    unknown = sum(v.status == "unknown" for v in verdicts)
    violated = [
        rules[v.number - 1]["text"]
        for v in verdicts
        if v.status == "violated" and 0 < v.number <= len(rules)
    ]
    share_unknown = unknown / len(verdicts) if verdicts else 0.0
    needs_review = label == "eligible" and (
        (assessment is None and reason is None) or share_unknown >= REVIEW_UNKNOWN_SHARE
    )
    return {
        "nct_id": trial["nct_id"],
        "title": trial.get("brief_title", ""),
        "label": label,
        "needs_review": needs_review,
        "why": reason or (assessment.summary if assessment else "no model answer"),
        "violated_rules": violated[:3],
        "rules_unknown": unknown,
        "rules_checked": len(verdicts),
        "url": f"https://clinicaltrials.gov/study/{trial['nct_id']}",
    }


def build_agent(tools: AgentTools):
    def understand(state: AgentState) -> AgentState:
        profile = tools.understand(state["patient"])
        return {
            "profile": profile.model_dump(),
            "log": [f"understand: likely {', '.join(profile.likely_conditions) or 'unknown'}"],
        }

    def retrieve(state: AgentState) -> AgentState:
        profile = PatientProfile.model_validate(state["profile"])
        candidates = tools.search(profile, state["patient"], state.get("k", 10))
        return {"candidates": candidates, "log": [f"retrieve: {len(candidates)} trials"]}

    def check(state: AgentState) -> AgentState:
        profile = PatientProfile.model_validate(state["profile"])
        results = []
        for rank, trial in enumerate(state["candidates"], start=1):
            result = assess_candidate(state["patient"], profile, trial, tools)
            results.append({**result, "retrieval_rank": rank})
        labels = [r["label"] for r in results]
        return {
            "results": results,
            "log": [
                f"check: {labels.count('eligible')} eligible, {labels.count('excluded')} "
                f"excluded, {labels.count('not_relevant')} not relevant"
            ],
        }

    def rank(state: AgentState) -> AgentState:
        ordered = sorted(
            state.get("results", []),
            key=lambda r: (LABEL_ORDER[r["label"]], r["retrieval_rank"]),
        )
        for position, result in enumerate(ordered, start=1):
            result["rank"] = position
        review = sum(r["needs_review"] for r in ordered)
        return {"results": ordered, "log": [f"rank: done, {review} flagged for human review"]}

    def has_candidates(state: AgentState) -> str:
        return "check" if state.get("candidates") else "rank"

    def traced(name, fn):
        def node(state: AgentState) -> AgentState:
            with tracer.start_as_current_span(f"agent.{name}"):
                return fn(state)

        return node

    graph = StateGraph(AgentState)
    for name, fn in [
        ("understand", understand),
        ("retrieve", retrieve),
        ("check", check),
        ("rank", rank),
    ]:
        graph.add_node(name, traced(name, fn))
    graph.add_edge(START, "understand")
    graph.add_edge("understand", "retrieve")
    graph.add_conditional_edges("retrieve", has_candidates, {"check": "check", "rank": "rank"})
    graph.add_edge("check", "rank")
    graph.add_edge("rank", END)
    return graph.compile()


def run_agent(tools: AgentTools, patient: str, k: int = 10) -> AgentState:
    with tracer.start_as_current_span("agent.run"):
        state = build_agent(tools).invoke({"patient": patient, "k": k, "log": []})
        results = state.get("results", [])
        set_attributes(
            k=k,
            trials=len(results),
            eligible=sum(r["label"] == "eligible" for r in results),
            needs_review=sum(r["needs_review"] for r in results),
        )
        return state
