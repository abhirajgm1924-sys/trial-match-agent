"""Real tools for the agent: Gemini for understanding and checking, two ways to search.

benchmark: dense search over the 26,585 judged TREC trials (scored against expert labels)
live:      ClinicalTrials.gov API, recruiting trials, optionally in one country
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from trialmatch.agent import AgentTools
from trialmatch.cache import JsonCache
from trialmatch.config import DATA_DIR, Settings
from trialmatch.corpus import age_to_years
from trialmatch.criteria import split_criteria
from trialmatch.ctgov import CtGovClient, parse_study
from trialmatch.eligibility import TrialAssessment, build_prompt
from trialmatch.embeddings import embed_cached
from trialmatch.llm import RateLimiter, cached_structured
from trialmatch.query import PROFILE_VERSION, PatientProfile, build_rewrite_prompt, query_text
from trialmatch.search import BM25Index, DenseIndex, reciprocal_rank_fusion, trial_document

SEARCH_MODES = ("hybrid", "fused", "rewritten", "original")  # hybrid scored best, see README


def make_understand(settings: Settings, cache: JsonCache, limiter: RateLimiter):
    def understand(patient: str) -> PatientProfile:
        prompt = build_rewrite_prompt(patient)
        profile, _ = cached_structured(
            prompt, PatientProfile, settings, cache, PROFILE_VERSION, limiter
        )
        return profile

    return understand


def make_check(settings: Settings, cache: JsonCache, limiter: RateLimiter, prompt: str = "v1"):
    # Same cache key as scripts.eval_eligibility, so answers from evaluation runs are reused.
    def check(patient: str, trial: dict[str, Any]) -> TrialAssessment | None:
        text = build_prompt(patient, trial, trial.get("rules", []), prompt)
        assessment, _ = cached_structured(
            text, TrialAssessment, settings, cache, f"TrialAssessment-{prompt}", limiter
        )
        return assessment

    return check


class BenchmarkSearch:
    """Search the judged benchmark trials.

    original:  embed the raw note
    rewritten: embed the model's diagnoses + search line
    fused:     both of the above, merged with RRF
    hybrid:    fused + BM25 on the rewrite (best on TREC 2022, the default)
    """

    def __init__(self, settings: Settings, cache: JsonCache, mode: str = "hybrid") -> None:
        if mode not in SEARCH_MODES:
            raise ValueError(f"mode must be one of {SEARCH_MODES}")
        self.settings, self.cache, self.mode = settings, cache, mode
        index_dir = DATA_DIR / "index"
        ids = json.loads((index_dir / "trial_ids.json").read_text())
        self.index = DenseIndex(ids, np.load(index_dir / "trial_vectors.npy"))
        trials = pd.read_parquet(DATA_DIR / "processed" / "trials.parquet")
        self.trials = {t["nct_id"]: t for t in trials.to_dict("records")}
        criteria = pd.read_parquet(DATA_DIR / "processed" / "criteria.parquet")
        self.rules = {
            nct: g.sort_values("position").to_dict("records")
            for nct, g in criteria.groupby("nct_id")
        }
        self.bm25 = None
        if mode == "hybrid":  # building the keyword index takes a few seconds
            self.bm25 = BM25Index(
                list(self.trials), [trial_document(t) for t in self.trials.values()]
            )

    def ranked_ids(self, profile: PatientProfile, patient: str, depth: int = 100) -> list[str]:
        texts = {"original": [patient], "rewritten": [query_text(profile)]}
        texts["fused"] = texts["hybrid"] = texts["original"] + texts["rewritten"]
        vectors = embed_cached(texts[self.mode], self.settings, self.cache)
        rankings = [self.index.search(v, depth) for v in vectors]
        dense = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings, top=depth)
        if self.bm25 is None:
            return dense
        keyword = self.bm25.search(query_text(profile), depth)
        return reciprocal_rank_fusion([keyword, dense], top=depth)

    def __call__(self, profile: PatientProfile, patient: str, k: int) -> list[dict[str, Any]]:
        return [
            {**self.trials[nct], "rules": self.rules.get(nct, [])}
            for nct in self.ranked_ids(profile, patient)[:k]
        ]


class LiveSearch:
    """Recruiting trials from ClinicalTrials.gov; tries the next likely condition if too few."""

    def __init__(self, location: str | None = None, client: CtGovClient | None = None) -> None:
        self.location = location
        self.client = client or CtGovClient()

    def __call__(self, profile: PatientProfile, patient: str, k: int) -> list[dict[str, Any]]:
        trials: list[dict[str, Any]] = []
        seen: set[str] = set()
        for condition in profile.likely_conditions:
            if len(trials) >= k:
                break
            _, studies = self.client.search(condition, location=self.location, page_size=max(k, 10))
            for study in studies:
                trial = self._convert(study)
                if trial["nct_id"] not in seen:
                    seen.add(trial["nct_id"])
                    trials.append(trial)
                if len(trials) == k:
                    break
        return trials

    @staticmethod
    def _convert(study: dict[str, Any]) -> dict[str, Any]:
        record = parse_study(study)
        items, _ = split_criteria(record.eligibility_criteria)
        return {
            "nct_id": record.nct_id,
            "brief_title": record.title,
            "conditions": record.conditions,
            "gender": record.sex,
            "min_age_years": age_to_years(record.minimum_age),
            "max_age_years": age_to_years(record.maximum_age),
            "countries": record.countries,
            "rules": [{"kind": i.kind, "text": i.text, "context": i.context} for i in items],
        }


def make_tools(
    settings: Settings,
    live: bool = False,
    location: str | None = None,
    mode: str = "hybrid",
    rpm: float = 14,
    prompt: str = "v1",
    cache: JsonCache | None = None,
    limiter: RateLimiter | None = None,
) -> AgentTools:
    cache, limiter = cache or JsonCache(), limiter or RateLimiter(rpm)
    search = LiveSearch(location) if live else BenchmarkSearch(settings, cache, mode)
    return AgentTools(
        understand=make_understand(settings, cache, limiter),
        search=search,
        check=make_check(settings, cache, limiter, prompt),
    )
