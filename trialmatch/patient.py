"""Pull age and sex out of a free-text patient summary with plain rules (no AI, no cost).

TREC topics almost always start like "A 58-year-old woman ..." or "A 6-month-old boy ...".
"""

from __future__ import annotations

import re

AGE_RE = re.compile(r"\b(\d{1,3})[\s-]*(year|yr|month|week|day)s?[\s-]*old\b", re.I)
UNIT_IN_YEARS = {"year": 1.0, "yr": 1.0, "month": 1 / 12, "week": 7 / 365.25, "day": 1 / 365.25}

FEMALE_WORDS = {"woman", "female", "girl", "lady", "she", "her", "mother", "pregnant"}
MALE_WORDS = {"man", "male", "boy", "gentleman", "he", "his", "father"}


def extract_age(text: str) -> float | None:
    match = AGE_RE.search(text)
    if not match:
        return None
    return round(int(match.group(1)) * UNIT_IN_YEARS[match.group(2).lower()], 3)


def extract_sex(text: str) -> str | None:
    """'female' / 'male' from the first gendered word, else None."""
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in FEMALE_WORDS:
            return "female"
        if word in MALE_WORDS:
            return "male"
    return None
