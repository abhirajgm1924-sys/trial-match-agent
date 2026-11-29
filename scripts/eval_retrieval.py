"""Score keyword, meaning and hybrid search on the 50 TREC 2022 patients.

    python -m scripts.eval_retrieval

Runs BM25 always; dense and hybrid only if scripts.embed_trials has finished.
Setting: we search the 26,585 judged trials (a re-ranking setting), so scores are higher
than official TREC runs that searched all 375,580 trials. Stated in the README.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from trialmatch.config import DATA_DIR, get_settings
from trialmatch.embeddings import DEFAULT_DIMENSIONS, embed
from trialmatch.metrics import evaluate, mean_metrics
from trialmatch.search import BM25Index, DenseIndex, reciprocal_rank_fusion, trial_document
from trialmatch.trec import load_qrels, load_topics

INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = DATA_DIR / "eval"
DEPTH = 100


def topic_vectors(topics: dict[str, str]) -> dict[str, list[float]]:
    """Embed the 50 patient descriptions once and cache them."""
    cache = INDEX_DIR / f"topic_vectors_{DEFAULT_DIMENSIONS}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ids = sorted(topics, key=int)
    result = embed([topics[i] for i in ids], get_settings(), DEFAULT_DIMENSIONS)
    vectors = dict(zip(ids, result.vectors, strict=True))
    cache.write_text(json.dumps(vectors))
    return vectors


def main() -> None:
    trials = pd.read_parquet(DATA_DIR / "processed" / "trials.parquet")
    trials = trials.sort_values("nct_id").reset_index(drop=True)
    topics = load_topics()
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    for q in load_qrels():
        labels[q.topic_id][q.nct_id] = q.relevance

    print("Building keyword index (BM25) ...")
    bm25 = BM25Index(trials["nct_id"], [trial_document(r) for r in trials.to_dict("records")])

    dense = None
    if (INDEX_DIR / "trial_vectors.npy").exists():
        ids = json.loads((INDEX_DIR / "trial_ids.json").read_text())
        dense = DenseIndex(ids, np.load(INDEX_DIR / "trial_vectors.npy"))
        qvecs = topic_vectors(topics)
    else:
        print("No trial vectors yet → only BM25 (run scripts.embed_trials first)")

    runs: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for topic_id in sorted(topics, key=int):
        runs["bm25"][topic_id] = bm25.search(topics[topic_id], DEPTH)
        if dense is not None:
            runs["dense"][topic_id] = dense.search(qvecs[topic_id], DEPTH)
            runs["hybrid"][topic_id] = reciprocal_rank_fusion(
                [runs["bm25"][topic_id], runs["dense"][topic_id]], top=DEPTH
            )

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    summary, rows = {}, []
    for method, ranked_by_topic in runs.items():
        per_topic = []
        for topic_id, ranked in ranked_by_topic.items():
            scores = evaluate(ranked, labels[topic_id])
            per_topic.append(scores)
            rows.append({"method": method, "topic": topic_id, **scores})
        summary[method] = mean_metrics(per_topic)

    (EVAL_DIR / "retrieval_runs.json").write_text(json.dumps(runs))
    (EVAL_DIR / "retrieval_summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rows).to_csv(EVAL_DIR / "retrieval_per_topic.csv", index=False)

    print(f"\nMean over {len(topics)} patients (search space: {len(trials):,} judged trials)")
    print(f"{'method':<8} {'nDCG@10':>8} {'P@10':>6} {'Recall@100':>11}")
    for method, m in summary.items():
        print(f"{method:<8} {m['ndcg@10']:>8.3f} {m['p@10']:>6.3f} {m['recall@100']:>11.3f}")
    print(f"\nSaved details to {EVAL_DIR}")


if __name__ == "__main__":
    main()
