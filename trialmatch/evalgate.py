"""Evaluation gate: results are tied to the exact prompts and search code that produced them.

Each eval script stores a fingerprint (hash) of the components it measured next to its
scores in evals/results/. CI recomputes the fingerprints from the current code:
- a prompt or search change without a fresh evaluation → "stale", CI fails
- fresh results below the floors in evals/thresholds.json → "regression", CI fails
So quality is checked on every push without CI calling a paid or rate-limited model.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import io
import json
import textwrap
import tokenize
from pathlib import Path
from typing import Any

from trialmatch import eligibility, query, search
from trialmatch.config import REPO_ROOT

EVALS_DIR = REPO_ROOT / "evals"
RESULTS_DIR = EVALS_DIR / "results"


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def _code(fn) -> str:
    """A function's source without comments, docstring or blank lines.

    Plain text on purpose: ast.dump and ast.unparse both change between Python versions,
    and CI runs a different version than most laptops.
    """
    src = textwrap.dedent(inspect.getsource(fn))
    lines = src.splitlines()
    first = ast.parse(src).body[0].body[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant):
        if isinstance(first.value.value, str):
            for i in range(first.lineno - 1, first.end_lineno):
                lines[i] = ""
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT:
            row, col = tok.start
            lines[row - 1] = lines[row - 1][:col]
    return "\n".join(line.rstrip() for line in lines if line.strip())


def fingerprints() -> dict[str, str]:
    """Hash of each measured component, computed from the current code."""
    src = _code
    fps = {
        "query_prompt": _hash(query.PROMPT, query.PROFILE_VERSION, src(query.query_text)),
        "retrieval": _hash(
            src(search.trial_document), src(search.tokenize), src(search.reciprocal_rank_fusion)
        ),
    }
    shared = src(eligibility.format_rules) + src(eligibility.final_label)
    for version, prompt in eligibility.PROMPTS.items():
        fps[f"eligibility_{version}"] = _hash(prompt, shared, src(eligibility.structured_check))
    return fps


def save_result(name: str, components: list[str], metrics: dict[str, Any]) -> Path:
    """Write a committed copy of an eval result, stamped with its component fingerprints."""
    current = fingerprints()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    record = {"fingerprints": {c: current[c] for c in components}, "metrics": metrics}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def lookup(metrics: dict[str, Any], dotted: str) -> Any:
    """'hybrid (rewrite).ndcg@10' → metrics['hybrid (rewrite)']['ndcg@10']."""
    value: Any = metrics
    for key in dotted.split("."):
        value = value[key]
    return value


def check(thresholds: dict[str, dict[str, float]]) -> list[tuple[str, str, str]]:
    """Return rows of (result, check, outcome) where outcome starts with OK, STALE or LOW."""
    current = fingerprints()
    rows = []
    for name, floors in thresholds.items():
        path = RESULTS_DIR / f"{name}.json"
        if not path.exists():
            rows.append((name, "result file", "MISSING: run the eval and commit evals/results"))
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        stale = [c for c, fp in record["fingerprints"].items() if current.get(c) != fp]
        if stale:
            rows.append((name, "fingerprint", f"STALE: {', '.join(stale)} changed, re-run eval"))
            continue
        for metric, floor in floors.items():
            value = lookup(record["metrics"], metric)
            outcome = "OK" if value >= floor else "LOW"
            rows.append((name, metric, f"{outcome}: {value:.3f} (floor {floor:.3f})"))
    return rows
