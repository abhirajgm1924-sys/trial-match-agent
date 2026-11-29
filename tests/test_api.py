from fastapi.testclient import TestClient

from trialmatch.agent import AgentTools
from trialmatch.api import Budget, create_app
from trialmatch.eligibility import RuleVerdict, TrialAssessment
from trialmatch.llm import QuotaExhausted
from trialmatch.query import PatientProfile

NOTE = "A 58-year-old woman with type 2 diabetes on metformin, HbA1c 8%."
PROFILE = PatientProfile(
    age=58,
    sex="female",
    likely_conditions=["Type 2 diabetes"],
    key_findings=[],
    search_query="type 2 diabetes",
)
TRIAL = {
    "nct_id": "NCT1",
    "brief_title": "Live trial",
    "conditions": ["Diabetes"],
    "gender": "All",
    "min_age_years": 18.0,
    "max_age_years": None,
    "rules": [{"kind": "inclusion", "text": "Type 2 diabetes"}],
}


def fake_factory(seen=None, fail=None):
    def check(note, trial):
        if fail:
            raise fail
        return TrialAssessment(
            relevant=True,
            rules=[RuleVerdict(number=1, status="satisfied", evidence="T2D")],
            summary="fits",
        )

    def factory(location):
        if seen is not None:
            seen.append(location)
        return AgentTools(lambda n: PROFILE, lambda p, n, k: [TRIAL][:k], check)

    return factory


def client(**kwargs):
    budget = kwargs.pop("budget", Budget(per_day=100, per_visitor=100, window_s=600))
    return TestClient(create_app(budget=budget, **kwargs))


def test_page_and_health():
    c = client(tools_factory=fake_factory())
    assert c.get("/health").json() == {"status": "ok"}
    page = c.get("/")
    assert page.status_code == 200 and "synthetic notes only" in page.text


def test_match_returns_ranked_results_and_passes_country():
    seen = []
    c = client(tools_factory=fake_factory(seen))
    res = c.post("/api/match", json={"note": NOTE, "location": "Switzerland", "k": 3})
    data = res.json()
    assert res.status_code == 200 and seen == ["Switzerland"]
    assert data["likely_conditions"] == ["Type 2 diabetes"]
    assert data["results"][0]["label"] == "eligible"
    assert "not medical advice" in data["disclaimer"].lower()


def test_input_validation():
    c = client(tools_factory=fake_factory())
    assert c.post("/api/match", json={"note": "too short"}).status_code == 422
    assert c.post("/api/match", json={"note": NOTE, "k": 50}).status_code == 422


def test_budget_limits_requests():
    c = client(
        tools_factory=fake_factory(), budget=Budget(per_day=100, per_visitor=2, window_s=600)
    )
    codes = [c.post("/api/match", json={"note": NOTE}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]

    daily = client(
        tools_factory=fake_factory(), budget=Budget(per_day=1, per_visitor=9, window_s=1)
    )
    assert daily.post("/api/match", json={"note": NOTE}).status_code == 200
    second = daily.post("/api/match", json={"note": NOTE})
    assert second.status_code == 429 and "daily limit" in second.json()["detail"]


def test_quota_and_upstream_errors():
    quota = client(tools_factory=fake_factory(fail=QuotaExhausted("429")))
    res = quota.post("/api/match", json={"note": NOTE})
    assert res.status_code == 503 and "quota" in res.json()["detail"]

    broken = client(tools_factory=fake_factory(fail=ConnectionError("down")))
    assert broken.post("/api/match", json={"note": NOTE}).status_code == 502
