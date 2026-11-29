"""Retrieval metrics, computed per patient and averaged.

Labels from the TREC answer key: 2 = eligible, 1 = excluded, 0 = not relevant.
- nDCG@10  graded: eligible counts 2, excluded 1 (rewards eligible trials near the top)
- P@10     share of the top 10 that are eligible
- Recall@100  share of all topically relevant trials (eligible or excluded) found in the top 100;
              this is what matters for a first-stage search that feeds a slower, smarter checker
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int = 10) -> float:
    gains = [float(labels.get(doc_id, 0)) for doc_id in ranked[:k]]
    ideal = sorted((float(v) for v in labels.values()), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best > 0 else 0.0


def precision_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int = 10) -> float:
    return sum(labels.get(d, 0) == 2 for d in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], labels: Mapping[str, int], k: int = 100) -> float:
    relevant = {d for d, v in labels.items() if v >= 1}
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def evaluate(ranked: Sequence[str], labels: Mapping[str, int]) -> dict[str, float]:
    return {
        "ndcg@10": ndcg_at_k(ranked, labels, 10),
        "p@10": precision_at_k(ranked, labels, 10),
        "recall@100": recall_at_k(ranked, labels, 100),
    }


def mean_metrics(per_topic: Sequence[Mapping[str, float]]) -> dict[str, float]:
    keys = per_topic[0].keys() if per_topic else []
    return {k: round(sum(m[k] for m in per_topic) / len(per_topic), 4) for k in keys}
