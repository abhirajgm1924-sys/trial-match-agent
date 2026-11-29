"""Spot-check the criteria splitting: raw text next to the rules we extracted.

python -m scripts.inspect_criteria            # 3 random trials
python -m scripts.inspect_criteria --n 5 --structure unstructured
python -m scripts.inspect_criteria --nct NCT00000102
"""

from __future__ import annotations

import argparse

import pandas as pd

from trialmatch.config import DATA_DIR

PROCESSED = DATA_DIR / "processed"


def _age(value: float) -> str:
    return "any" if pd.isna(value) else f"{value:g}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--structure", default=None, help="both / inclusion_only / unstructured")
    parser.add_argument("--nct", default=None, help="show one specific trial")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    trials = pd.read_parquet(PROCESSED / "trials.parquet")
    criteria = pd.read_parquet(PROCESSED / "criteria.parquet")

    if args.nct:
        sample = trials[trials["nct_id"] == args.nct]
    else:
        pool = trials
        if args.structure:
            pool = trials[trials["criteria_structure"] == args.structure]
        sample = pool.sample(min(args.n, len(pool)), random_state=args.seed)

    for _, trial in sample.iterrows():
        print("=" * 90)
        print(f"{trial['nct_id']} | {trial['brief_title']}")
        print(
            f"structure={trial['criteria_structure']}  gender={trial['gender']}  "
            f"age={_age(trial['min_age_years'])}–{_age(trial['max_age_years'])}"
        )
        print("-" * 40 + " RAW (first 1200 chars)")
        print(trial["criteria_raw"][:1200])
        print("-" * 40 + " SPLIT")
        rows = criteria[criteria["nct_id"] == trial["nct_id"]].sort_values("position")
        for _, rule in rows.iterrows():
            has_context = isinstance(rule["context"], str) and rule["context"]
            context = f"[{rule['context']}] " if has_context else ""
            label = f"{rule['kind'][:3].upper()} {rule['position']:>2}"
            print(f"  {label}: {context}{rule['text'][:150]}")
    print("=" * 90)


if __name__ == "__main__":
    main()
