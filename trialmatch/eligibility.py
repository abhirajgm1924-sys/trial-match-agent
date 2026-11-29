"""Decide whether a patient is eligible for a trial, rule by rule.

Two layers:
1. Structured check by code (free, exact): patient age vs the trial's age limits, and sex.
2. Text rules by the language model: for each numbered rule, satisfied / violated / unknown,
   with a short evidence quote, plus whether the trial is about the patient's condition.

The final label is computed by code from those answers (transparent and testable):
not relevant  if the trial is not about the patient's condition
excluded      if any rule is violated (or age/sex don't fit)
eligible      otherwise (unknown rules don't exclude: the summary simply doesn't say)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field

MAX_RULES = 40  # long rule lists get cut off; the median trial has 11 rules
MAX_RULE_CHARS = 400

Status = Literal["satisfied", "violated", "unknown"]
Label = Literal["eligible", "excluded", "not_relevant"]


class RuleVerdict(BaseModel):
    number: int = Field(description="The rule number from the list")
    status: Status = Field(
        description=(
            "satisfied: patient meets this inclusion rule / does NOT have this exclusion; "
            "violated: patient clearly fails this inclusion rule / clearly HAS this exclusion; "
            "unknown: the summary does not say"
        )
    )
    evidence: str = Field(description="Short quote from the patient summary, or 'not mentioned'")


class TrialAssessment(BaseModel):
    relevant: bool = Field(description="Does this trial study the patient's main condition(s)?")
    rules: list[RuleVerdict]
    summary: str = Field(description="One sentence explaining the decision")


PROMPT = """You are screening a synthetic patient for a clinical trial. This is a research \
benchmark, not medical advice.

PATIENT SUMMARY
{patient}

TRIAL {nct_id}: {title}
Conditions studied: {conditions}

ELIGIBILITY RULES (kind in brackets)
{rules}

Instructions:
- First decide "relevant": does this trial study the patient's main condition(s) or a \
condition the summary strongly suggests?
- Then give a verdict for EVERY numbered rule:
  satisfied = the patient meets this inclusion rule, or does NOT have this exclusion condition
  violated  = the patient clearly fails this inclusion rule, or clearly HAS this exclusion condition
  unknown   = the summary does not give enough information
- Use only facts in the summary plus basic clinical common sense (for example, a male \
patient is not pregnant). Do not invent test results.
- Read rules as a whole list: an "any of the following" line applies to the items below it.
"""


# v2 adds guidance for "one of the following" style rules, which v1 sometimes marked as
# violated one by one, and asks for a summary that agrees with the verdicts.
PROMPT_V2 = (
    PROMPT
    + """- Alternatives: some inclusion rules list several groups or conditions where meeting ANY \
ONE is enough (for example "one of the following", or consecutive lines naming different \
diseases, ages or populations). If the patient meets one alternative, mark the others \
satisfied too. Mark alternatives violated only if the patient meets none of them.
- A rule written for a different group than the patient (for example rules about women \
when the patient is male, or about children when the patient is an adult) is satisfied, \
unless it clearly excludes the patient.
- The summary must agree with the verdicts: if any rule is violated, name it.
"""
)
PROMPTS = {"v1": PROMPT, "v2": PROMPT_V2}


def structured_check(age: float | None, sex: str | None, trial: dict[str, Any]) -> str | None:
    """Return a reason if age or sex rule out the patient, else None."""
    min_age, max_age = trial.get("min_age_years"), trial.get("max_age_years")
    if age is not None:
        if _is_number(min_age) and age < min_age:
            return f"age {age:g} below minimum {min_age:g}"
        if _is_number(max_age) and age > max_age:
            return f"age {age:g} above maximum {max_age:g}"
    gender = (trial.get("gender") or "All").lower()
    if sex and gender in {"male", "female"} and sex != gender:
        return f"trial is for {gender} participants only"
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not math.isnan(value)


def format_rules(rules: Sequence[dict[str, Any]]) -> tuple[str, int]:
    """Numbered rule list for the prompt; returns (text, number of rules shown)."""
    lines = []
    for n, rule in enumerate(rules[:MAX_RULES], start=1):
        context = rule.get("context")
        prefix = f"{context}: " if isinstance(context, str) and context else ""
        text = (prefix + rule["text"])[:MAX_RULE_CHARS]
        lines.append(f"{n}. [{rule['kind']}] {text}")
    return "\n".join(lines), len(lines)


def build_prompt(
    patient: str, trial: dict[str, Any], rules: Sequence[dict[str, Any]], version: str = "v1"
) -> str:
    rules_text, _ = format_rules(rules)
    conditions = trial.get("conditions")
    conditions_text = "; ".join(map(str, conditions)) if conditions is not None else ""
    return PROMPTS[version].format(
        patient=patient.strip(),
        nct_id=trial["nct_id"],
        title=trial.get("brief_title", ""),
        conditions=conditions_text or "not listed",
        rules=rules_text or "(no rules listed)",
    )


def final_label(assessment: TrialAssessment | None, structural_reason: str | None) -> Label:
    if assessment is not None and not assessment.relevant:
        return "not_relevant"
    if structural_reason:
        return "excluded"
    if assessment is not None and any(r.status == "violated" for r in assessment.rules):
        return "excluded"
    return "eligible"
