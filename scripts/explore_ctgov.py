"""First look at live ClinicalTrials.gov data: recruiting trials in a country.

python -m scripts.explore_ctgov
python -m scripts.explore_ctgov --condition "breast cancer" --location Germany
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trialmatch.config import DATA_DIR
from trialmatch.ctgov import CtGovClient, parse_study


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="type 2 diabetes")
    parser.add_argument("--location", default="Switzerland")
    parser.add_argument("--show", type=int, default=3, help="trials to print")
    args = parser.parse_args(argv)

    total, studies = CtGovClient().search(args.condition, location=args.location)
    trials = [parse_study(s) for s in studies]
    print(f"Recruiting '{args.condition}' trials with a site in {args.location}: {total}")
    print(f"Fetched first page: {len(trials)}\n")

    lengths = [len(t.eligibility_criteria) for t in trials]
    if lengths:
        print(
            f"Eligibility text length (chars): min {min(lengths)}, "
            f"avg {sum(lengths) // len(lengths)}, max {max(lengths)}\n"
        )

    for t in trials[: args.show]:
        print(f"{t.nct_id} | {t.title}")
        print(f"  sex={t.sex} age={t.minimum_age}–{t.maximum_age} countries={t.countries[:5]}")
        print("  criteria (first 400 chars):")
        print("  " + t.eligibility_criteria[:400].replace("\n", "\n  "))
        print()

    out = Path(DATA_DIR) / "samples" / "ctgov_sample.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([t.__dict__ for t in trials], indent=2), encoding="utf-8")
    print(f"Saved {len(trials)} parsed trials to {out}")


if __name__ == "__main__":
    main()
