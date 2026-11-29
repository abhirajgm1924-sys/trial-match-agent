import json

import pytest

from scripts.trace_report import load_spans, summarize
from trialmatch import evalgate
from trialmatch.agent import AgentTools, run_agent
from trialmatch.cache import JsonCache
from trialmatch.config import get_settings
from trialmatch.eligibility import RuleVerdict, TrialAssessment
from trialmatch.llm import cached_structured
from trialmatch.query import PatientProfile
from trialmatch.tracing import setup_tracing

PROFILE = PatientProfile(
    age=58,
    sex="female",
    likely_conditions=["Type 2 diabetes"],
    key_findings=[],
    search_query="type 2 diabetes",
)
TRIAL = {
    "nct_id": "NCT1",
    "brief_title": "T",
    "conditions": ["Diabetes"],
    "gender": "All",
    "min_age_years": 18.0,
    "max_age_years": None,
    "rules": [{"kind": "inclusion", "text": "x"}],
}


# ---------- tracing ----------


def test_tracing_writes_spans_for_agent_and_cache(tmp_path):
    path = setup_tracing("test", directory=tmp_path)
    cache, settings = JsonCache(tmp_path / "cache"), get_settings()

    def check(patient, trial):
        answer, _ = cached_structured(
            "prompt",
            TrialAssessment,
            settings,
            cache,
            "v1",
            generate=lambda p, s, st: TrialAssessment(
                relevant=True,
                rules=[RuleVerdict(number=1, status="satisfied", evidence="x")],
                summary="ok",
            ),
        )
        return answer

    tools = AgentTools(
        lambda n: PROFILE, lambda p, n, k: [TRIAL, {**TRIAL, "nct_id": "NCT2"}], check
    )
    run_agent(tools, "A 58-year-old woman.", k=2)

    spans = load_spans([path])
    names = {s["name"] for s in spans}
    assert {
        "agent.run",
        "agent.understand",
        "agent.retrieve",
        "agent.check",
        "agent.rank",
        "llm.call",
    } <= names
    run = next(s for s in spans if s["name"] == "agent.run")
    assert run["attributes"]["trials"] == 2 and run["attributes"]["eligible"] == 2
    calls = [s for s in spans if s["name"] == "llm.call"]
    assert [c["attributes"]["cache_hit"] for c in calls] == [False, True]  # 2nd trial: cached

    report = summarize(spans)
    assert report["cache"]["hit_rate"] == 0.5 and report["agent_runs"]["count"] == 1


def test_report_costs_and_latency_from_spans():
    def gen(ms, tin, tout, trace="t1", status="OK"):
        return {
            "name": "llm.generate",
            "trace_id": trace,
            "duration_ms": ms,
            "status": status,
            "attributes": {
                "model": "gemini-3.5-flash-lite",
                "input_tokens": tin,
                "output_tokens": tout,
            },
        }

    spans = [gen(1000, 2000, 400), gen(3000, 2000, 400), gen(50, 0, 0, status="ERROR")]
    m = summarize(spans)["model_calls"]
    assert m["count"] == 3 and m["errors"] == 1
    assert m["latency_ms_p50"] == 2000
    # 2000 in x $0.30/M + 400 out x $2.50/M = $0.0016 per call
    assert m["paid_tier_usd_per_call"] == pytest.approx(0.0016)


# ---------- eval gate ----------


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(evalgate, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_gate_passes_fresh_good_results(results_dir):
    evalgate.save_result(
        "retrieval", ["query_prompt", "retrieval"], {"hybrid (rewrite)": {"ndcg@10": 0.656}}
    )
    rows = evalgate.check({"retrieval": {"hybrid (rewrite).ndcg@10": 0.63}})
    assert rows[0][2].startswith("OK")


def test_gate_flags_low_stale_and_missing(results_dir):
    evalgate.save_result("eligibility_v1", ["eligibility_v1"], {"accuracy": 0.50})
    assert evalgate.check({"eligibility_v1": {"accuracy": 0.58}})[0][2].startswith("LOW")

    path = results_dir / "eligibility_v1.json"
    record = json.loads(path.read_text())
    record["fingerprints"]["eligibility_v1"] = "prompt-was-edited"
    path.write_text(json.dumps(record))
    assert evalgate.check({"eligibility_v1": {"accuracy": 0.58}})[0][2].startswith("STALE")

    assert evalgate.check({"nothing": {"x": 1}})[0][2].startswith("MISSING")


def test_prompt_versions_have_different_fingerprints():
    fps = evalgate.fingerprints()
    assert fps["eligibility_v1"] != fps["eligibility_v2"]
    assert fps == evalgate.fingerprints()  # deterministic


def test_fingerprint_ignores_comments_and_docstrings():
    def a(x):
        """Old docstring."""
        return x + 1  # old comment

    def b(x):
        # rewritten comment
        return x + 1

    def c(x):
        return x + 2

    assert evalgate._code(a).replace("def a", "def b") == evalgate._code(b)
    assert evalgate._code(b).replace("def b", "def c") != evalgate._code(c)
