import json
from pathlib import Path

import pytest

from trialmatch.config import azure_base_endpoint
from trialmatch.ctgov import CtGovClient, parse_study
from trialmatch.trec import parse_qrels, summarize_qrels

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_study_flattens_fields():
    study = json.loads((FIXTURES / "study_minimal.json").read_text())
    trial = parse_study(study)
    assert trial.nct_id == "NCT00000001"
    assert trial.overall_status == "RECRUITING"
    assert trial.minimum_age == "18 Years"
    assert trial.countries == ["Germany", "Switzerland"]  # unique + sorted
    assert "Exclusion Criteria" in trial.eligibility_criteria


def test_parse_study_tolerates_missing_sections():
    trial = parse_study({})
    assert trial.nct_id == "" and trial.countries == [] and trial.eligibility_criteria == ""


def test_azure_endpoint_accepts_full_target_uri():
    full = (
        "https://foundry-x.cognitiveservices.azure.com/openai/deployments/"
        "text-embedding-3-large/embeddings?api-version=2023-05-15"
    )
    assert azure_base_endpoint(full) == "https://foundry-x.cognitiveservices.azure.com/"
    with pytest.raises(ValueError):
        azure_base_endpoint("not a url")


def test_parse_and_summarize_qrels():
    text = "1 0 NCT01 2\n1 0 NCT02 0\n2 0 NCT01 1\nbad line\n"
    qrels = parse_qrels(text)
    assert len(qrels) == 3
    summary = summarize_qrels(qrels)
    assert summary["topics"] == 2
    assert summary["unique_trials_judged"] == 2
    assert summary["by_label"] == {"eligible": 1, "not relevant": 1, "excluded": 1}


def test_ctgov_client_uses_cache(tmp_path, monkeypatch):
    client = CtGovClient(cache_dir=tmp_path, pause_s=0)
    calls = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"totalCount": 1, "studies": [{}]}

    def fake_get(url, params, timeout):
        calls.append(url)
        return FakeResponse()

    monkeypatch.setattr(client.session, "get", fake_get)
    total, studies = client.search("diabetes", location="Switzerland")
    assert total == 1 and len(list(studies)) == 1
    client.search("diabetes", location="Switzerland")  # second call: from cache
    assert len(calls) == 1
