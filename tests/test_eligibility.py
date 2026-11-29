import math

import pytest

from trialmatch.cache import JsonCache
from trialmatch.eligibility import (
    MAX_RULES,
    RuleVerdict,
    TrialAssessment,
    build_prompt,
    final_label,
    format_rules,
    structured_check,
)
from trialmatch.patient import extract_age, extract_sex

TRIAL = {
    "nct_id": "NCT1",
    "brief_title": "Insulin in Type 2 Diabetes",
    "conditions": ["Type 2 Diabetes"],
    "min_age_years": 18.0,
    "max_age_years": 75.0,
    "gender": "All",
}
RULES = [
    {"kind": "inclusion", "text": "Type 2 diabetes", "context": None},
    {"kind": "exclusion", "text": "Pregnancy", "context": float("nan")},  # NaN from parquet
    {"kind": "unspecified", "text": "Age: 18 and over", "context": "PATIENT CHARACTERISTICS"},
]


# ---------- patient.py ----------


@pytest.mark.parametrize(
    ("text", "age", "sex"),
    [
        ("A 58-year-old woman with type 2 diabetes", 58.0, "female"),
        ("A 6-month-old boy is brought in by his mother", 0.5, "male"),
        ("19 years old male came to clinic", 19.0, "male"),
        ("Patient presents with fever.", None, None),
    ],
)
def test_extract_age_and_sex(text, age, sex):
    assert extract_age(text) == age
    assert extract_sex(text) == sex


# ---------- structured check ----------


def test_structured_check_age_and_sex():
    assert structured_check(30, "male", TRIAL) is None
    assert "below minimum" in structured_check(16, "female", TRIAL)
    assert "above maximum" in structured_check(80, "female", TRIAL)
    assert "female participants only" in structured_check(40, "male", {**TRIAL, "gender": "Female"})


def test_structured_check_handles_missing_limits():
    open_trial = {**TRIAL, "min_age_years": math.nan, "max_age_years": None, "gender": None}
    assert structured_check(3, "male", open_trial) is None
    assert structured_check(None, None, TRIAL) is None  # unknown age/sex never excludes


# ---------- prompt ----------


def test_format_rules_numbers_and_context():
    text, n = format_rules(RULES)
    assert n == 3
    assert "1. [inclusion] Type 2 diabetes" in text
    assert "2. [exclusion] Pregnancy" in text  # NaN context ignored
    assert "3. [unspecified] PATIENT CHARACTERISTICS: Age: 18 and over" in text


def test_format_rules_caps_long_lists():
    many = [{"kind": "exclusion", "text": f"rule {i}"} for i in range(100)]
    _, n = format_rules(many)
    assert n == MAX_RULES


def test_build_prompt_contains_patient_trial_and_rules():
    prompt = build_prompt("A 58-year-old woman.", TRIAL, RULES)
    assert "A 58-year-old woman." in prompt and "TRIAL NCT1" in prompt
    assert "Conditions studied: Type 2 Diabetes" in prompt and "1. [inclusion]" in prompt


# ---------- final label ----------


def _assessment(relevant, *statuses):
    return TrialAssessment(
        relevant=relevant,
        rules=[RuleVerdict(number=i, status=s, evidence="x") for i, s in enumerate(statuses, 1)],
        summary="test",
    )


def test_final_label_logic():
    assert final_label(_assessment(False, "satisfied"), None) == "not_relevant"
    assert final_label(_assessment(True, "satisfied", "violated"), None) == "excluded"
    assert final_label(_assessment(True, "satisfied", "unknown"), None) == "eligible"
    assert final_label(None, "age 16 below minimum 18") == "excluded"
    assert final_label(_assessment(True, "satisfied"), "trial is for female only") == "excluded"


# ---------- cache ----------


def test_json_cache_roundtrip(tmp_path):
    cache = JsonCache(tmp_path)
    key = JsonCache.key("model", "prompt", "v1")
    assert cache.get(key) is None
    cache.set(key, {"relevant": True})
    assert cache.get(key) == {"relevant": True}
    assert JsonCache.key("model", "prompt", "v2") != key  # schema change → new answers
