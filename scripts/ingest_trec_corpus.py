"""Session 2 pipeline: download the TREC trial collection, keep the judged trials,
clean and split their eligibility criteria, and save tidy tables.

    python -m scripts.ingest_trec_corpus              # full run (downloads ~1.8 GB once)
    python -m scripts.ingest_trec_corpus --limit 200  # quick trial run on 200 trials

Outputs (in data/processed/):
    trials.parquet       one row per judged trial (26,585 expected)
    criteria.parquet     one row per eligibility rule (inclusion / exclusion / unspecified)
    ingest_report.json   counts and data-quality numbers for the README
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter

import pandas as pd

from trialmatch.config import DATA_DIR
from trialmatch.corpus import CORPUS_PARTS, download_part, iter_trial_xml, parse_trial_xml
from trialmatch.criteria import split_criteria
from trialmatch.trec import load_qrels

OUT_DIR = DATA_DIR / "processed"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="stop after N trials (testing)")
    args = parser.parse_args(argv)
    started = time.time()

    judged = {q.nct_id for q in load_qrels()}
    print(f"Judged trials in the TREC 2022 answer key: {len(judged):,}")

    print("\nStep 1/3: download (skips files already downloaded)")
    zips = [download_part(part) for part in CORPUS_PARTS]

    print("\nStep 2/3: parse the judged trials from the zips")
    trials, criteria_rows = [], []
    structures: Counter[str] = Counter()
    for xml_bytes in iter_trial_xml(zips, wanted=judged):
        trial = parse_trial_xml(xml_bytes)
        items, structure = split_criteria(trial["criteria_raw"])
        trial["criteria_structure"] = structure
        trial["n_inclusion"] = sum(i.kind == "inclusion" for i in items)
        trial["n_exclusion"] = sum(i.kind == "exclusion" for i in items)
        structures[structure] += 1
        trials.append(trial)
        criteria_rows.extend(
            {
                "nct_id": trial["nct_id"],
                "kind": i.kind,
                "position": i.position,
                "context": i.context,
                "text": i.text,
            }
            for i in items
        )
        if len(trials) % 2000 == 0:
            print(f"  parsed {len(trials):,} trials ...")
        if args.limit and len(trials) >= args.limit:
            break

    print("\nStep 3/3: save tables")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trials_df = pd.DataFrame(trials)
    criteria_df = pd.DataFrame(criteria_rows)
    trials_df.to_parquet(OUT_DIR / "trials.parquet", index=False)
    criteria_df.to_parquet(OUT_DIR / "criteria.parquet", index=False)

    found = set(trials_df["nct_id"])
    items_per_trial = (trials_df["n_inclusion"] + trials_df["n_exclusion"]).tolist()
    report = {
        "judged_trials_expected": len(judged),
        "trials_parsed": len(trials_df),
        "judged_trials_missing_from_corpus": len(judged - found) if not args.limit else None,
        "criteria_rules": len(criteria_df),
        "rules_by_kind": criteria_df["kind"].value_counts().to_dict(),
        "criteria_structure": dict(structures),
        "median_rules_per_trial": statistics.median(items_per_trial) if items_per_trial else 0,
        "trials_with_min_age": int(trials_df["min_age_years"].notna().sum()),
        "trials_with_max_age": int(trials_df["max_age_years"].notna().sum()),
        "gender": trials_df["gender"].value_counts(dropna=False).to_dict(),
        "trials_without_conditions": int((trials_df["conditions"].str.len() == 0).sum()),
        "seconds": round(time.time() - started, 1),
    }
    (OUT_DIR / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))

    print("\nReport:")
    for key, value in report.items():
        print(f"  {key}: {value}")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
