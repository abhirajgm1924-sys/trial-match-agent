"""Session 4: check eligibility for each patient's top-k trials and score it on TREC 2022.

    python -m scripts.eval_eligibility --topics 2 --k 5 --show 1   # smoke test, ~10 calls
    python -m scripts.eval_eligibility                             # full: 50 patients x top 10

Candidates come from the dense search run (scripts.eval_retrieval). Every model answer is
cached, so a run stopped by the daily quota simply continues the next day where it stopped.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from collections import Counter, defaultdict

import pandas as pd
from pydantic import ValidationError

from trialmatch.cache import JsonCache
from trialmatch.config import DATA_DIR, get_settings
from trialmatch.eligibility import (
    TrialAssessment,
    build_prompt,
    final_label,
    format_rules,
    structured_check,
)
from trialmatch.evalgate import save_result
from trialmatch.llm import generate_structured, http_status
from trialmatch.metrics import ndcg_at_k, precision_at_k
from trialmatch.patient import extract_age, extract_sex
from trialmatch.tracing import set_attributes, setup_tracing, tracer
from trialmatch.trec import load_qrels, load_topics

EVAL_DIR = DATA_DIR / "eval"
GOLD_NAMES = {2: "eligible", 1: "excluded", 0: "not_relevant"}
LABEL_ORDER = {"eligible": 0, "excluded": 1, "not_relevant": 2}


class QuotaExhausted(Exception):
    pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", type=int, default=50, help="first N patients")
    parser.add_argument("--k", type=int, default=10, help="top-k trials per patient")
    parser.add_argument("--model", default=None, help="override CHAT_MODEL")
    parser.add_argument("--rpm", type=float, default=14, help="max model calls per minute")
    parser.add_argument("--show", type=int, default=0, help="print N assessments in full")
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v1", help="prompt version")
    args = parser.parse_args(argv)

    trace_file = setup_tracing(f"eval_eligibility_{args.prompt}")
    settings = get_settings()
    if args.model:
        settings = dataclasses.replace(settings, chat_model=args.model)
    cache = JsonCache()

    runs = json.loads((EVAL_DIR / "retrieval_runs.json").read_text())["dense"]
    trials = pd.read_parquet(DATA_DIR / "processed" / "trials.parquet")
    trial_by_id = {t["nct_id"]: t for t in trials.to_dict("records")}
    criteria = pd.read_parquet(DATA_DIR / "processed" / "criteria.parquet")
    rules_by_id = {
        nct: group.sort_values("position").to_dict("records")
        for nct, group in criteria.groupby("nct_id")
    }
    topics = load_topics()
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    for q in load_qrels():
        labels[q.topic_id][q.nct_id] = q.relevance

    topic_ids = sorted(topics, key=int)[: args.topics]
    rows, calls, cached_hits, errors, shown = [], 0, 0, 0, 0
    last_call = 0.0
    started = time.time()
    print(
        f"Model: {settings.chat_model} | prompt {args.prompt} | "
        f"patients: {len(topic_ids)} | top-{args.k} trials each"
    )

    try:
        for topic_id in topic_ids:
            patient = topics[topic_id]
            age, sex = extract_age(patient), extract_sex(patient)
            for rank, nct_id in enumerate(runs[topic_id][: args.k], start=1):
                with tracer.start_as_current_span("eligibility.pair"):
                    trial = trial_by_id[nct_id]
                    rules = rules_by_id.get(nct_id, [])
                    reason = structured_check(age, sex, trial)
                    assessment, from_cache = None, False

                    if reason is None:  # only ask the model if age/sex don't already decide
                        prompt = build_prompt(patient, trial, rules, args.prompt)
                        key = JsonCache.key(
                            settings.chat_model, prompt, f"TrialAssessment-{args.prompt}"
                        )
                        stored = cache.get(key)
                        if stored is not None:
                            assessment, from_cache = TrialAssessment.model_validate(stored), True
                            cached_hits += 1
                        else:
                            wait = 60 / args.rpm - (time.time() - last_call)
                            if wait > 0:
                                time.sleep(wait)  # stay under the free tier's per-minute limit
                            last_call = time.time()
                            try:
                                assessment = generate_structured(prompt, TrialAssessment, settings)
                                cache.set(key, assessment.model_dump())
                                calls += 1
                            except ValidationError:
                                errors += 1  # model returned malformed JSON; counted, skipped
                            except Exception as exc:
                                if http_status(exc) == 429:
                                    raise QuotaExhausted from exc
                                raise

                    label = final_label(assessment, reason)
                    gold = labels[topic_id].get(nct_id, 0)
                    statuses = (
                        Counter(r.status for r in assessment.rules) if assessment else Counter()
                    )
                    rows.append(
                        {
                            "topic": topic_id,
                            "rank": rank,
                            "nct_id": nct_id,
                            "gold": GOLD_NAMES[gold],
                            "predicted": label,
                            "structural_reason": reason,
                            "relevant": assessment.relevant if assessment else None,
                            "rules_shown": format_rules(rules)[1],
                            "violated": statuses["violated"],
                            "unknown": statuses["unknown"],
                            "summary": assessment.summary if assessment else reason,
                            "from_cache": from_cache,
                        }
                    )
                    set_attributes(
                        topic=topic_id,
                        nct_id=nct_id,
                        label=label,
                        gold=GOLD_NAMES[gold],
                        from_cache=from_cache,
                        by_age_sex=reason is not None,
                    )
                    if assessment and shown < args.show:
                        shown += 1
                        print_assessment(patient, trial, rules, assessment, label, GOLD_NAMES[gold])
            done = len({r["topic"] for r in rows})
            print(f"  patient {topic_id} done ({done}/{len(topic_ids)}) | new calls {calls}")
    except QuotaExhausted:
        print("\nDaily model quota reached. Finished pairs are cached: re-run after ~09:00.")

    if not rows:
        print("Nothing to evaluate yet.")
        return
    report(rows, runs, labels, args, calls, cached_hits, errors, time.time() - started)
    print(f"Trace: {trace_file}  (python -m scripts.trace_report)")


def print_assessment(patient, trial, rules, assessment, label, gold) -> None:
    print("\n" + "=" * 90)
    print(f"PATIENT: {patient[:300]}...")
    print(f"TRIAL {trial['nct_id']}: {trial['brief_title']}")
    print(f"relevant={assessment.relevant} → predicted={label} | experts said: {gold}")
    for verdict in assessment.rules:
        rule = rules[verdict.number - 1]["text"][:90] if 0 < verdict.number <= len(rules) else "?"
        print(f"  {verdict.number:>2}. {verdict.status:<9} {rule}")
        if verdict.status != "unknown":
            print(f"      evidence: {verdict.evidence[:110]}")
    print(f"SUMMARY: {assessment.summary}")
    print("=" * 90 + "\n")


def report(rows, runs, labels, args, calls, cached_hits, errors, seconds) -> None:
    df = pd.DataFrame(rows)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.prompt == "v1" else f"_{args.prompt}"
    df.to_csv(EVAL_DIR / f"eligibility_predictions{suffix}.csv", index=False)

    names = ["eligible", "excluded", "not_relevant"]
    confusion = pd.crosstab(df["gold"], df["predicted"]).reindex(
        index=names, columns=names, fill_value=0
    )
    accuracy = float((df["gold"] == df["predicted"]).mean())
    per_class = {}
    for name in names:
        tp = int(confusion.loc[name, name])
        precision = tp / max(int(confusion[name].sum()), 1)
        recall = tp / max(int(confusion.loc[name].sum()), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        per_class[name] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }
    macro_f1 = sum(c["f1"] for c in per_class.values()) / len(per_class)

    # Re-ranking: within each patient's top-k, eligible first, then excluded, then not relevant.
    before, after = defaultdict(list), defaultdict(list)
    for topic_id, group in df.groupby("topic"):
        original = runs[topic_id][: args.k]
        order = {r.nct_id: (LABEL_ORDER[r.predicted], r.rank) for r in group.itertuples()}
        reranked = sorted(original, key=lambda d: order.get(d, (3, 999)))
        for k in (5, 10):
            before[f"ndcg@{k}"].append(ndcg_at_k(original, labels[topic_id], k))
            after[f"ndcg@{k}"].append(ndcg_at_k(reranked, labels[topic_id], k))
            before[f"p@{k}"].append(precision_at_k(original, labels[topic_id], k))
            after[f"p@{k}"].append(precision_at_k(reranked, labels[topic_id], k))

    def mean(values):
        return round(sum(values) / len(values), 4)

    summary = {
        "model": get_settings().chat_model if not args.model else args.model,
        "prompt": args.prompt,
        "patients": int(df["topic"].nunique()),
        "pairs": len(df),
        "decided_by_age_or_sex": int(df["structural_reason"].notna().sum()),
        "new_model_calls": calls,
        "cache_hits": cached_hits,
        "malformed_answers": errors,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_rows_gold_cols_predicted": confusion.to_dict(orient="index"),
        "rerank_before": {k: mean(v) for k, v in before.items()},
        "rerank_after": {k: mean(v) for k, v in after.items()},
        "minutes": round(seconds / 60, 1),
    }
    (EVAL_DIR / f"eligibility_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    if len(df) == 500:  # only a complete standard run (50 patients x top 10) counts for CI
        save_result(f"eligibility_{args.prompt}", [f"eligibility_{args.prompt}"], summary)

    print(
        f"\nPairs checked: {len(df)} ({summary['patients']} patients) | new calls {calls} | "
        f"cache hits {cached_hits} | decided by age/sex {summary['decided_by_age_or_sex']} | "
        f"malformed {errors}"
    )
    print("\nConfusion matrix (rows = experts, columns = our prediction):")
    print(confusion.to_string())
    print(f"\nAccuracy {accuracy:.3f} | macro-F1 {macro_f1:.3f}")
    for name, c in per_class.items():
        print(
            f"  {name:<13} precision {c['precision']:.3f}  recall {c['recall']:.3f}  "
            f"F1 {c['f1']:.3f}"
        )
    print("\nRe-ranking the top-k by our verdicts (before → after):")
    for k in before:
        print(f"  {k:<8} {mean(before[k]):.3f} → {mean(after[k]):.3f}")
    print(f"\nSaved to {EVAL_DIR}")


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    main()
