import asyncio
import json

from mcp import Client

from trialmatch.agent import AgentTools
from trialmatch.eligibility import RuleVerdict, TrialAssessment
from trialmatch.llm import QuotaExhausted
from trialmatch.mcp_server import create_server
from trialmatch.query import PatientProfile

NOTE = "A 58-year-old woman with type 2 diabetes."
PROFILE = PatientProfile(
    age=58,
    sex="female",
    likely_conditions=["Type 2 diabetes"],
    key_findings=[],
    search_query="type 2 diabetes",
)
TRIALS = {
    "NCT1": {
        "nct_id": "NCT1",
        "brief_title": "Good fit",
        "conditions": ["Diabetes"],
        "min_age_years": 18.0,
        "max_age_years": None,
        "gender": "All",
        "rules": [{"kind": "inclusion", "text": "Type 2 diabetes"}],
    },
    "NCT2": {
        "nct_id": "NCT2",
        "brief_title": "Men only",
        "conditions": ["Diabetes"],
        "min_age_years": 18.0,
        "max_age_years": None,
        "gender": "Male",
        "rules": [{"kind": "inclusion", "text": "Type 2 diabetes"}],
    },
}


class FakeService:
    def __init__(self, quota_left=True):
        self.quota_left = quota_left

    def understand(self, note):
        if not self.quota_left:
            raise QuotaExhausted("429")
        return PROFILE

    def check(self, note, trial):
        return TrialAssessment(
            relevant=True,
            rules=[RuleVerdict(number=1, status="satisfied", evidence="T2D")],
            summary="meets the rule",
        )

    def tools(self, source, location):
        return AgentTools(self.understand, lambda p, n, k: list(TRIALS.values())[:k], self.check)

    def trial(self, nct_id):
        return TRIALS[nct_id]


def call(server, coro_fn):
    async def go():
        async with Client(server) as client:
            return await coro_fn(client)

    return asyncio.run(go())


def test_lists_the_four_tools():
    names = call(create_server(FakeService()), lambda c: c.list_tools())
    assert sorted(t.name for t in names.tools) == [
        "check_eligibility",
        "match_trials",
        "search_trials",
        "understand_patient",
    ]


def test_search_and_match_return_structured_results():
    server = create_server(FakeService())
    found = call(server, lambda c: c.call_tool("search_trials", {"note": NOTE, "k": 2}))
    assert [t["nct_id"] for t in found.structured_content["trials"]] == ["NCT1", "NCT2"]

    match = call(server, lambda c: c.call_tool("match_trials", {"note": NOTE, "k": 2}))
    data = match.structured_content
    assert [(r["nct_id"], r["label"]) for r in data["results"]] == [
        ("NCT1", "eligible"),
        ("NCT2", "excluded"),
    ]
    assert "not medical advice" in data["disclaimer"].lower()


def test_check_eligibility_and_resource():
    server = create_server(FakeService())
    result = call(
        server, lambda c: c.call_tool("check_eligibility", {"note": NOTE, "nct_id": "NCT2"})
    )
    assert result.structured_content["label"] == "excluded"
    assert "male" in result.structured_content["why"]

    resource = call(server, lambda c: c.read_resource("trial://NCT1"))
    assert json.loads(resource.contents[0].text)["rules"][0]["number"] == 1


def test_friendly_errors():
    server = create_server(FakeService())
    missing = call(
        server, lambda c: c.call_tool("check_eligibility", {"note": NOTE, "nct_id": "NCT404"})
    )
    assert missing.is_error and "not found" in missing.content[0].text

    tired = create_server(FakeService(quota_left=False))
    out = call(tired, lambda c: c.call_tool("understand_patient", {"note": NOTE}))
    assert out.is_error and "quota" in out.content[0].text
