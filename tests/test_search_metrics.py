import math

import numpy as np
import pytest

from trialmatch.metrics import mean_metrics, ndcg_at_k, precision_at_k, recall_at_k
from trialmatch.search import (
    BM25Index,
    DenseIndex,
    reciprocal_rank_fusion,
    tokenize,
    trial_document,
)

LABELS = {"A": 2, "B": 1, "C": 0, "D": 2}  # A, D eligible; B excluded; C not relevant


def test_trial_document_includes_what_the_trial_is_about():
    doc = trial_document(
        {
            "brief_title": "Insulin in Type 2 Diabetes",
            "official_title": "Insulin in Type 2 Diabetes",
            "conditions": ["Type 2 Diabetes"],
            "keywords": [],
            "interventions": ["Insulin glargine"],
            "brief_summary": "x" * 5000,
        },
        summary_chars=100,
    )
    assert doc.count("Insulin in Type 2 Diabetes") == 1  # duplicate title not repeated
    assert "Conditions: Type 2 Diabetes" in doc and "Interventions: Insulin glargine" in doc
    assert len(doc) < 300  # summary truncated


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("A 58-year-old patient with T2DM, HbA1c 8.4%") == [
        "58",
        "t2dm",
        "hba1c",
        "8",
        "4",
    ]


def test_bm25_ranks_the_matching_trial_first():
    index = BM25Index(
        ["T1", "T2", "T3"],
        ["breast cancer chemotherapy", "type 2 diabetes insulin", "asthma inhaler children"],
    )
    assert index.search("woman with diabetes on insulin", k=2)[0] == "T2"


def test_dense_index_uses_cosine_similarity():
    index = DenseIndex(["X", "Y"], np.array([[1.0, 0.0], [0.0, 10.0]]))
    assert index.search([0.1, 0.9], k=2) == ["Y", "X"]  # direction matters, not length


def test_rrf_rewards_agreement_between_rankings():
    fused = reciprocal_rank_fusion([["A", "B", "C"], ["B", "A", "D"]], top=4)
    assert set(fused[:2]) == {"A", "B"} and set(fused[2:]) == {"C", "D"}


def test_precision_and_recall():
    ranked = ["A", "C", "B"]
    assert precision_at_k(ranked, LABELS, k=2) == 0.5  # only A is eligible in top 2
    assert recall_at_k(ranked, LABELS, k=3) == pytest.approx(2 / 3)  # A, B of A, B, D


def test_ndcg_perfect_and_imperfect():
    assert ndcg_at_k(["A", "D", "B", "C"], LABELS, k=4) == pytest.approx(1.0)
    worse = ndcg_at_k(["C", "B", "D", "A"], LABELS, k=4)
    ideal = 2 + 2 / math.log2(3) + 1 / math.log2(4)
    actual = 0 + 1 / math.log2(3) + 2 / math.log2(4) + 2 / math.log2(5)
    assert worse == pytest.approx(actual / ideal)


def test_mean_metrics():
    assert mean_metrics([{"p@10": 0.2}, {"p@10": 0.4}]) == {"p@10": 0.3}


def test_trial_document_accepts_numpy_arrays_from_parquet():
    doc = trial_document(
        {
            "brief_title": "T",
            "conditions": np.array(["Asthma"]),
            "keywords": np.array([]),
            "interventions": None,
        }
    )
    assert "Conditions: Asthma" in doc and "Keywords" not in doc
