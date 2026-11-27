"""TREC Clinical Trials 2022 benchmark: patient topics + relevance judgments (qrels).

Topics come from ir_datasets; the qrels file is downloaded from NIST and cached.
Relevance labels: 0 = not relevant, 1 = excluded (patient fails a criterion), 2 = eligible.
The 375,580-trial corpus (~1.8 GB zipped) is NOT downloaded here; that's Session 2.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import requests

from trialmatch.config import CACHE_DIR

DATASET_ID = "clinicaltrials/2021/trec-ct-2022"
QRELS_URL = "https://trec.nist.gov/data/trials/qrels2022.txt"
LABELS = {0: "not relevant", 1: "excluded", 2: "eligible"}


@dataclass(frozen=True)
class Qrel:
    topic_id: str
    nct_id: str
    relevance: int


def parse_qrels(text: str) -> list[Qrel]:
    """Standard TREC qrels lines: '<topic> <iteration> <doc_id> <relevance>'."""
    qrels = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        topic, _iteration, doc_id, relevance = parts
        qrels.append(Qrel(topic_id=topic, nct_id=doc_id, relevance=int(relevance)))
    return qrels


def load_qrels(cache_dir: Path = CACHE_DIR / "trec") -> list[Qrel]:
    path = cache_dir / "qrels2022.txt"
    if not path.exists():
        response = requests.get(QRELS_URL, timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text, encoding="utf-8")
    return parse_qrels(path.read_text(encoding="utf-8"))


def load_topics() -> dict[str, str]:
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    return {q.query_id: q.text for q in dataset.queries_iter()}


def summarize_qrels(qrels: list[Qrel]) -> dict[str, object]:
    by_label = Counter(LABELS.get(q.relevance, str(q.relevance)) for q in qrels)
    topics = {q.topic_id for q in qrels}
    trials = {q.nct_id for q in qrels}
    return {
        "judgments": len(qrels),
        "topics": len(topics),
        "unique_trials_judged": len(trials),
        "by_label": dict(by_label),
        "avg_judged_per_topic": round(len(qrels) / max(len(topics), 1), 1),
    }
