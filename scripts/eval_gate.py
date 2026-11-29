"""CI quality gate: fail if eval results are stale or below their floors.

    python -m scripts.eval_gate

Runs in GitHub Actions on every push; needs no API keys and makes no model calls.
"""

from __future__ import annotations

import json
import sys

from trialmatch.evalgate import EVALS_DIR, check


def main() -> int:
    thresholds = json.loads((EVALS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    rows = check(thresholds)
    width = max(len(r[0]) + len(r[1]) for r in rows) + 3
    for name, metric, outcome in rows:
        print(f"{name + ' · ' + metric:<{width}} {outcome}")
    failed = [r for r in rows if not r[2].startswith("OK")]
    print(
        f"\nEval gate: {'FAILED' if failed else 'passed'} ({len(rows) - len(failed)}/{len(rows)})"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
