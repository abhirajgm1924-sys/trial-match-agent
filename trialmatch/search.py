"""Candidate retrieval: keyword search (BM25), meaning search (embeddings), and hybrid (RRF).

All three return a ranked list of NCT IDs for a patient description. They only decide which
trials are worth a closer look; checking the actual rules comes later (Session 4).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

STOPWORDS = set(
    """a an and are as at be been but by for from had has have he her his i in is it its
    of on or she that the their they this to was were which who will with with without
    not no than then there these those he him patient patients year years old""".split()
)


def _as_list(value: Any) -> list[str]:
    """Parquet list columns come back as numpy arrays; None/NaN mean empty."""
    if value is None or isinstance(value, float):
        return []
    return [str(v) for v in value]


def trial_document(trial: dict[str, Any], summary_chars: int = 1000) -> str:
    """The text that represents a trial for search: what it is about, not its rule details."""
    parts = [trial.get("brief_title") or ""]
    official = trial.get("official_title") or ""
    if official and official != parts[0]:
        parts.append(official)
    conditions = _as_list(trial.get("conditions"))
    if conditions:
        parts.append("Conditions: " + "; ".join(conditions))
    keywords = _as_list(trial.get("keywords"))
    if keywords:
        parts.append("Keywords: " + "; ".join(keywords))
    interventions = _as_list(trial.get("interventions"))
    if interventions:
        parts.append("Interventions: " + "; ".join(interventions))
    summary = trial.get("brief_summary") or ""
    if summary:
        parts.append(summary[:summary_chars])
    return "\n".join(p for p in parts if p)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Classic keyword ranking: rewards rare words that appear in both query and trial."""

    def __init__(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        from rank_bm25 import BM25Okapi

        self.ids = list(ids)
        self._bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 100) -> list[str]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores)[:k]
        return [self.ids[i] for i in top]


class DenseIndex:
    """Meaning search: cosine similarity between the query vector and every trial vector."""

    def __init__(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        self.ids = list(ids)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self._matrix = (vectors / np.clip(norms, 1e-12, None)).astype(np.float32)

    def search(self, query_vector: Sequence[float], k: int = 100) -> list[str]:
        q = np.asarray(query_vector, dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        scores = self._matrix @ q
        top = np.argsort(-scores)[:k]
        return [self.ids[i] for i in top]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, top: int = 100
) -> list[str]:
    """Merge rankings: each list gives a trial 1/(k + rank) points; highest total wins.

    Robust and parameter-light: a trial ranked well by either method rises to the top.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: -x[1])[:top]]
