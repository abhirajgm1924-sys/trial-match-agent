"""Minimal ClinicalTrials.gov API v2 client with an on-disk cache.

Docs: https://clinicaltrials.gov/data-api/api
Every response is cached under data/cache/ctgov/, so re-running exploration or tests
never hits the API twice for the same request (polite to the API, and reproducible).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from trialmatch.config import CACHE_DIR

BASE_URL = "https://clinicaltrials.gov/api/v2"


@dataclass(frozen=True)
class TrialRecord:
    nct_id: str
    title: str
    overall_status: str | None
    conditions: list[str]
    sex: str | None
    minimum_age: str | None
    maximum_age: str | None
    eligibility_criteria: str
    countries: list[str] = field(default_factory=list)


def parse_study(study: dict[str, Any]) -> TrialRecord:
    """Flatten the nested API v2 study JSON into the fields we need."""
    protocol = study.get("protocolSection", {})
    ident = protocol.get("identificationModule", {})
    status = protocol.get("statusModule", {})
    conditions = protocol.get("conditionsModule", {})
    eligibility = protocol.get("eligibilityModule", {})
    locations = protocol.get("contactsLocationsModule", {}).get("locations", [])
    countries = sorted({loc["country"] for loc in locations if loc.get("country")})
    return TrialRecord(
        nct_id=ident.get("nctId", ""),
        title=ident.get("briefTitle", ""),
        overall_status=status.get("overallStatus"),
        conditions=conditions.get("conditions", []),
        sex=eligibility.get("sex"),
        minimum_age=eligibility.get("minimumAge"),
        maximum_age=eligibility.get("maximumAge"),
        eligibility_criteria=eligibility.get("eligibilityCriteria", ""),
        countries=countries,
    )


class CtGovClient:
    def __init__(self, cache_dir: Path = CACHE_DIR / "ctgov", pause_s: float = 0.5) -> None:
        self.cache_dir = cache_dir
        self.pause_s = pause_s  # be polite: short pause between real API calls
        self.session = requests.Session()

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        key = hashlib.sha256(json.dumps([path, params], sort_keys=True).encode()).hexdigest()
        cached = self.cache_dir / f"{key[:32]}.json"
        if cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))
        response = self.session.get(f"{BASE_URL}{path}", params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(data), encoding="utf-8")
        time.sleep(self.pause_s)
        return data

    def get_study(self, nct_id: str) -> dict[str, Any]:
        return self._get(f"/studies/{nct_id}", {"format": "json"})

    def search(
        self,
        condition: str,
        location: str | None = None,
        status: str = "RECRUITING",
        page_size: int = 50,
        max_pages: int = 1,
    ) -> tuple[int, Iterator[dict[str, Any]]]:
        """Return (total matching studies, iterator over study JSON)."""
        params: dict[str, Any] = {
            "query.cond": condition,
            "filter.overallStatus": status,
            "pageSize": page_size,
            "countTotal": "true",
            "format": "json",
        }
        if location:
            params["query.locn"] = location
        first = self._get("/studies", params)
        total = int(first.get("totalCount", 0))

        def pages() -> Iterator[dict[str, Any]]:
            page, data = 1, first
            while True:
                yield from data.get("studies", [])
                token = data.get("nextPageToken")
                if not token or page >= max_pages:
                    return
                page += 1
                data = self._get("/studies", {**params, "pageToken": token})

        return total, pages()
