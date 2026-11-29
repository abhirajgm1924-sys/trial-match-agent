"""Step 1 of the agent: turn a free-text patient note into a search-ready profile.

Patient notes describe symptoms ("cough, weight loss, mass on CT"); trials are indexed by
diagnoses ("non-small cell lung cancer"). Asking the model for the likely diagnoses first
bridges that vocabulary gap before we search.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PROFILE_VERSION = "PatientProfile-v1"


class PatientProfile(BaseModel):
    age: float | None = Field(description="Age in years if stated, else null")
    sex: Literal["female", "male", "unknown"]
    likely_conditions: list[str] = Field(
        description="1-3 most likely diagnoses, standard medical names, most likely first"
    )
    key_findings: list[str] = Field(description="Up to 6 short facts relevant to trial eligibility")
    search_query: str = Field(
        description="One line a clinical-trial registry search would match, max 30 words"
    )


PROMPT = """You help search a clinical-trial registry for a synthetic patient. This is a \
research benchmark, not medical advice.

PATIENT NOTE
{patient}

Return:
- age: age in years if the note states it (months/weeks converted to years), else null
- sex: female, male or unknown
- likely_conditions: the 1-3 most likely diagnoses or conditions, using the standard names a \
trial registry would use, most likely first. If the note describes symptoms without naming a \
diagnosis, give the most likely diagnosis.
- key_findings: up to 6 short facts that matter for trial eligibility (stage or severity, \
prior treatments, key lab values, important other conditions)
- search_query: one line that a trial registry search would match: the main condition(s) plus \
the most important findings, at most 30 words, no patient-specific numbers like age
"""


def build_rewrite_prompt(patient: str) -> str:
    return PROMPT.format(patient=patient.strip())


def query_text(profile: PatientProfile) -> str:
    """Text to embed for search: diagnoses first (they matter most), then the query line."""
    conditions = "; ".join(profile.likely_conditions)
    return f"{conditions}. {profile.search_query}".strip(". ")
