import pytest

from trialmatch import embeddings
from trialmatch.agent import AgentTools, assess_candidate, run_agent
from trialmatch.cache import JsonCache
from trialmatch.config import get_settings
from trialmatch.eligibility import RuleVerdict, TrialAssessment
from trialmatch.llm import QuotaExhausted, RateLimiter, cached_structured
from trialmatch.query import PatientProfile, build_rewrite_prompt, query_text
from trialmatch.tools import LiveSearch

PATIENT = "A 58-year-old woman with type 2 diabetes on metformin."
PROFILE = PatientProfile(
    age=58,
    sex="female",
    likely_conditions=["Type 2 diabetes"],
    key_findings=["on metformin"],
    search_query="type 2 diabetes metformin",
)


def trial(nct, n_rules=2, **extra):
    rules = [{"kind": "inclusion", "text": f"rule {i}"} for i in range(1, n_rules + 1)]
    return {
        "nct_id": nct,
        "brief_title": f"Trial {nct}",
        "conditions": ["Diabetes"],
        "min_age_years": 18.0,
        "max_age_years": None,
        "gender": "All",
        "rules": rules,
        **extra,
    }


def verdicts(*statuses, relevant=True):
    return TrialAssessment(
        relevant=relevant,
        rules=[RuleVerdict(number=i, status=s, evidence="x") for i, s in enumerate(statuses, 1)],
        summary="because",
    )


def fake_tools(answers, candidates):
    calls = []

    def check(patient, t):
        calls.append(t["nct_id"])
        return answers[t["nct_id"]]

    tools = AgentTools(
        understand=lambda patient: PROFILE,
        search=lambda profile, patient, k: candidates[:k],
        check=check,
    )
    return tools, calls


# ---------- query rewrite ----------


def test_query_text_puts_diagnoses_first():
    assert query_text(PROFILE).startswith("Type 2 diabetes. type 2 diabetes metformin")
    assert PATIENT in build_rewrite_prompt(PATIENT)


# ---------- one candidate ----------


def test_assess_candidate_labels_and_review_flag():
    tools, _ = fake_tools({"A": verdicts("satisfied", "unknown", "unknown")}, [])
    result = assess_candidate(PATIENT, PROFILE, trial("A", 3), tools)
    assert result["label"] == "eligible"
    assert result["needs_review"]  # 2 of 3 rules unknown
    assert result["url"].endswith("/A")


def test_assess_candidate_lists_violated_rules():
    tools, _ = fake_tools({"B": verdicts("satisfied", "violated")}, [])
    result = assess_candidate(PATIENT, PROFILE, trial("B"), tools)
    assert result["label"] == "excluded" and result["violated_rules"] == ["rule 2"]
    assert not result["needs_review"]


def test_age_or_sex_mismatch_skips_the_model():
    tools, calls = fake_tools({}, [])
    result = assess_candidate(PATIENT, PROFILE, trial("C", gender="Male"), tools)
    assert result["label"] == "excluded" and "male" in result["why"]
    assert calls == []  # no model call needed


# ---------- whole graph ----------


def test_agent_ranks_eligible_first_and_logs_steps():
    candidates = [trial("X"), trial("Y"), trial("Z", gender="Male")]
    answers = {"X": verdicts("violated", "satisfied"), "Y": verdicts("satisfied", "satisfied")}
    tools, calls = fake_tools(answers, candidates)
    state = run_agent(tools, PATIENT, k=3)
    assert [r["nct_id"] for r in state["results"]] == ["Y", "X", "Z"]
    assert [r["rank"] for r in state["results"]] == [1, 2, 3]
    assert state["results"][0]["retrieval_rank"] == 2
    assert calls == ["X", "Y"]
    assert [line.split(":")[0] for line in state["log"]] == [
        "understand",
        "retrieve",
        "check",
        "rank",
    ]


def test_agent_with_no_candidates_skips_checking():
    tools, calls = fake_tools({}, [])
    state = run_agent(tools, PATIENT)
    assert state["results"] == [] and calls == []
    assert [line.split(":")[0] for line in state["log"]] == ["understand", "retrieve", "rank"]


# ---------- shared helpers ----------


def test_cached_structured_caches_and_maps_quota(tmp_path):
    cache, settings, calls = JsonCache(tmp_path), get_settings(), []

    def generate(prompt, schema, s):
        calls.append(prompt)
        return PROFILE

    first, cached1 = cached_structured(
        "p", PatientProfile, settings, cache, "v1", generate=generate
    )
    again, cached2 = cached_structured(
        "p", PatientProfile, settings, cache, "v1", generate=generate
    )
    assert first == again == PROFILE and (cached1, cached2) == (False, True) and len(calls) == 1

    class Quota(Exception):
        code = 429

    def over_quota(prompt, schema, s):
        raise Quota("RESOURCE_EXHAUSTED")

    with pytest.raises(QuotaExhausted):
        cached_structured("new", PatientProfile, settings, cache, "v1", generate=over_quota)


def test_rate_limiter_allows_burst_then_waits():
    import time

    limiter = RateLimiter(2, window_s=0.3)
    start = time.monotonic()
    limiter.wait()
    limiter.wait()
    assert time.monotonic() - start < 0.1  # burst of 2 goes straight through
    limiter.wait()
    assert time.monotonic() - start >= 0.29  # third call waits for the window
    RateLimiter(0).wait()  # disabled


def test_embed_cached_only_sends_missing(tmp_path, monkeypatch):
    sent = []

    def fake_embed(texts, settings, dimensions=None):
        sent.append(list(texts))
        return embeddings.EmbeddingResult([[float(len(t))] for t in texts], 0)

    monkeypatch.setattr(embeddings, "embed", fake_embed)
    cache, settings = JsonCache(tmp_path), get_settings()
    assert embeddings.embed_cached(["ab", "c"], settings, cache) == [[2.0], [1.0]]
    assert embeddings.embed_cached(["ab", "xyz"], settings, cache) == [[2.0], [3.0]]
    assert sent == [["ab", "c"], ["xyz"]]


# ---------- live search ----------


def study(nct):
    return {
        "protocolSection": {
            "identificationModule": {"nctId": nct, "briefTitle": "Live trial"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "conditionsModule": {"conditions": ["Type 2 Diabetes"]},
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion Criteria:\n* Type 2 diabetes\n\n"
                "Exclusion Criteria:\n* Pregnancy",
                "sex": "ALL",
                "minimumAge": "18 Years",
            },
        }
    }


class FakeCtGov:
    def __init__(self, by_condition):
        self.by_condition, self.asked = by_condition, []

    def search(self, condition, location=None, page_size=50):
        self.asked.append((condition, location))
        found = self.by_condition.get(condition, [])
        return len(found), iter([study(n) for n in found])


def test_live_search_converts_api_studies():
    client = FakeCtGov({"Type 2 diabetes": ["NCT9"]})
    trials = LiveSearch("Switzerland", client=client)(PROFILE, PATIENT, k=5)
    assert client.asked == [("Type 2 diabetes", "Switzerland")]
    t = trials[0]
    assert t["nct_id"] == "NCT9" and t["min_age_years"] == 18.0 and t["max_age_years"] is None
    assert [r["kind"] for r in t["rules"]] == ["inclusion", "exclusion"]


def test_live_search_tries_next_condition_and_dedupes():
    profile = PROFILE.model_copy(
        update={"likely_conditions": ["Kallmann syndrome", "Hypogonadism"]}
    )
    client = FakeCtGov({"Kallmann syndrome": ["NCT1"], "Hypogonadism": ["NCT1", "NCT2", "NCT3"]})
    trials = LiveSearch(client=client)(profile, PATIENT, k=3)
    assert [t["nct_id"] for t in trials] == ["NCT1", "NCT2", "NCT3"]
    assert len(client.asked) == 2


def test_prompt_v2_adds_alternatives_rule():
    from trialmatch.eligibility import build_prompt

    t = trial("A")
    v1, v2 = build_prompt(PATIENT, t, t["rules"]), build_prompt(PATIENT, t, t["rules"], "v2")
    assert v2.startswith(v1.rstrip("\n")) and "ANY ONE is enough" in v2 and "ANY" not in v1
