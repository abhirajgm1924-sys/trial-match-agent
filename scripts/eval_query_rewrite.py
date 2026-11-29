"""Session 5: does rewriting the patient note into diagnoses improve search?

    python -m scripts.eval_query_rewrite            # 50 Gemini calls (cached) + 50 embeddings

Compares, over the 50 TREC 2022 patients:
  dense (note)        — Session 3 baseline: embed the raw patient note
  dense (rewrite)     — embed the model's diagnoses + search line
  dense (fused)       — both rankings combined with RRF
  bm25 (rewrite)      — keyword search with the rewrite (it now has diagnosis words)
  hybrid (rewrite)    — bm25 (rewrite) + dense (fused), RRF
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from trialmatch.cache import JsonCache
from trialmatch.config import DATA_DIR, get_settings
from trialmatch.embeddings import embed_cached
from trialmatch.evalgate import save_result
from trialmatch.llm import QuotaExhausted, RateLimiter, cached_structured
from trialmatch.metrics import evaluate, mean_metrics
from trialmatch.query import PROFILE_VERSION, PatientProfile, build_rewrite_prompt, query_text
from trialmatch.search import BM25Index, DenseIndex, reciprocal_rank_fusion, trial_document
from trialmatch.tracing import setup_tracing
from trialmatch.trec import load_qrels, load_topics

INDEX_DIR, EVAL_DIR = DATA_DIR / "index", DATA_DIR / "eval"
DEPTH = 100


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="override CHAT_MODEL")
    parser.add_argument("--rpm", type=float, default=14)
    parser.add_argument("--show", type=int, default=3, help="print N rewrites")
    args = parser.parse_args(argv)

    trace_file = setup_tracing("eval_query_rewrite")
    settings = get_settings()
    if args.model:
        settings = dataclasses.replace(settings, chat_model=args.model)
    cache, limiter = JsonCache(), RateLimiter(args.rpm)
    topics = load_topics()
    topic_ids = sorted(topics, key=int)
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    for q in load_qrels():
        labels[q.topic_id][q.nct_id] = q.relevance

    print(f"Rewriting {len(topic_ids)} patient notes with {settings.chat_model} ...")
    profiles: dict[str, PatientProfile] = {}
    new_calls = 0
    try:
        for topic_id in topic_ids:
            profile, cached = cached_structured(
                build_rewrite_prompt(topics[topic_id]),
                PatientProfile,
                settings,
                cache,
                PROFILE_VERSION,
                limiter,
            )
            profiles[topic_id] = profile
            new_calls += not cached
    except QuotaExhausted:
        print(f"\nDaily quota reached after {len(profiles)} rewrites (saved). Re-run after ~09:00.")
        return
    print(f"  done: {new_calls} new calls, {len(topic_ids) - new_calls} from cache")

    for topic_id in topic_ids[: args.show]:
        p = profiles[topic_id]
        print(f"\n  Patient {topic_id}: {topics[topic_id][:140].strip()}...")
        print(f"    → likely: {', '.join(p.likely_conditions)}")
        print(f"    → query:  {p.search_query}")

    print("\nSearching ...")
    ids = json.loads((INDEX_DIR / "trial_ids.json").read_text())
    dense = DenseIndex(ids, np.load(INDEX_DIR / "trial_vectors.npy"))
    trials = pd.read_parquet(DATA_DIR / "processed" / "trials.parquet").sort_values("nct_id")
    bm25 = BM25Index(trials["nct_id"], [trial_document(r) for r in trials.to_dict("records")])

    rewrites = [query_text(profiles[t]) for t in topic_ids]
    rewrite_vecs = dict(zip(topic_ids, embed_cached(rewrites, settings, cache), strict=True))
    note_vecs = dict(
        zip(topic_ids, embed_cached([topics[t] for t in topic_ids], settings, cache), strict=True)
    )

    runs: dict[str, dict[str, list[str]]] = defaultdict(dict)
    for t in topic_ids:
        note = dense.search(note_vecs[t], DEPTH)
        rewrite = dense.search(rewrite_vecs[t], DEPTH)
        fused = reciprocal_rank_fusion([note, rewrite], top=DEPTH)
        keyword = bm25.search(query_text(profiles[t]), DEPTH)
        runs["dense (note)"][t] = note
        runs["dense (rewrite)"][t] = rewrite
        runs["dense (fused)"][t] = fused
        runs["bm25 (rewrite)"][t] = keyword
        runs["hybrid (rewrite)"][t] = reciprocal_rank_fusion([keyword, fused], top=DEPTH)

    summary = {}
    for method, by_topic in runs.items():
        summary[method] = mean_metrics([evaluate(r, labels[t]) for t, r in by_topic.items()])

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "rewrite_runs.json").write_text(json.dumps(runs))
    (EVAL_DIR / "rewrite_summary.json").write_text(json.dumps(summary, indent=2))
    save_result("retrieval", ["query_prompt", "retrieval"], summary)
    (EVAL_DIR / "patient_profiles.json").write_text(
        json.dumps({t: p.model_dump() for t, p in profiles.items()}, indent=2)
    )

    print(f"\n{'method':<18} {'nDCG@10':>8} {'P@10':>6} {'Recall@100':>11}")
    for method, m in summary.items():
        print(f"{method:<18} {m['ndcg@10']:>8.3f} {m['p@10']:>6.3f} {m['recall@100']:>11.3f}")
    best = max(summary, key=lambda m: summary[m]["ndcg@10"])
    print(f"\nBest by nDCG@10: {best}. Saved to {EVAL_DIR}")
    print(f"Trace: {trace_file}")


if __name__ == "__main__":
    main()
