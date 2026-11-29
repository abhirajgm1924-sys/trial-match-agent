"""Cost and latency report from the trace files.

    python -m scripts.trace_report                 # newest trace file
    python -m scripts.trace_report --all           # every file in data/traces
    python -m scripts.trace_report --file data/traces/agent_....jsonl

Our runs use the free tier (real cost $0); "paid-tier cost" shows what the same tokens
would cost at list prices, which is what a production deployment would pay.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from trialmatch.config import DATA_DIR
from trialmatch.tracing import TRACE_DIR

# USD per 1M tokens (input, output). Sources: ai.google.dev pricing (Gemini 3.5 Flash-Lite,
# standard paid tier, checked Nov 2026); Azure OpenAI text-embedding-3-large list price.
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "text-embedding-3-large": (0.13, 0.0),
}


def load_spans(files: list[Path]) -> list[dict]:
    spans = []
    for path in files:
        with path.open(encoding="utf-8") as f:
            spans.extend(json.loads(line) for line in f if line.strip())
    return spans


def cost(span: dict) -> float | None:
    a = span["attributes"]
    price = PRICES.get(a.get("model", ""))
    if price is None:
        return None
    return (a.get("input_tokens", 0) * price[0] + a.get("output_tokens", 0) * price[1]) / 1e6


def pct(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def summarize(spans: list[dict]) -> dict:
    by_name: dict[str, list[dict]] = defaultdict(list)
    for s in spans:
        by_name[s["name"]].append(s)

    gens = by_name["llm.generate"]
    ok = [s for s in gens if s["status"] != "ERROR"]
    lat = [s["duration_ms"] for s in ok]
    tin = [s["attributes"].get("input_tokens", 0) for s in ok]
    tout = [s["attributes"].get("output_tokens", 0) for s in ok]
    gen_costs = [c for c in (cost(s) for s in ok) if c is not None]
    calls = by_name["llm.call"]
    hits = sum(bool(s["attributes"].get("cache_hit")) for s in calls)
    embeds = by_name["embed"]

    report: dict = {
        "model_calls": {
            "count": len(gens),
            "errors": len(gens) - len(ok),
            "with_retries": sum("retries" in s["attributes"] for s in gens),
            "latency_ms_p50": round(pct(lat, 50)),
            "latency_ms_p95": round(pct(lat, 95)),
            "input_tokens_avg": round(float(np.mean(tin))) if tin else 0,
            "output_tokens_avg": round(float(np.mean(tout))) if tout else 0,
            "paid_tier_usd_per_call": round(float(np.mean(gen_costs)), 6) if gen_costs else None,
            "paid_tier_usd_total": round(sum(gen_costs), 4),
        },
        "cache": {
            "lookups": len(calls),
            "hits": hits,
            "hit_rate": round(hits / len(calls), 3) if calls else None,
        },
        "embeddings": {
            "requests": len(embeds),
            "tokens": sum(s["attributes"].get("input_tokens", 0) for s in embeds),
        },
    }

    pairs = by_name["eligibility.pair"]
    if pairs:
        report["eligibility_pairs"] = {
            "count": len(pairs),
            "decided_by_age_sex": sum(bool(s["attributes"].get("by_age_sex")) for s in pairs),
            "from_cache": sum(bool(s["attributes"].get("from_cache")) for s in pairs),
            "latency_ms_p50": round(pct([s["duration_ms"] for s in pairs], 50)),
        }

    runs = by_name["agent.run"]
    if runs:
        trace_cost: dict[str, float] = defaultdict(float)
        trace_calls: dict[str, int] = defaultdict(int)
        for s in ok:
            trace_cost[s["trace_id"]] += cost(s) or 0.0
            trace_calls[s["trace_id"]] += 1
        steps = {
            name.split(".", 1)[1]: round(pct([s["duration_ms"] for s in by_name[name]], 50))
            for name in ("agent.understand", "agent.retrieve", "agent.check", "agent.rank")
            if by_name[name]
        }
        report["agent_runs"] = {
            "count": len(runs),
            "seconds_p50": round(pct([s["duration_ms"] for s in runs], 50) / 1000, 1),
            "seconds_p95": round(pct([s["duration_ms"] for s in runs], 95) / 1000, 1),
            "step_ms_p50": steps,
            "model_calls_per_run": round(
                float(np.mean([trace_calls[s["trace_id"]] for s in runs])), 1
            ),
            "paid_tier_usd_per_run": round(
                float(np.mean([trace_cost[s["trace_id"]] for s in runs])), 5
            ),
        }
    return report


def print_report(report: dict, files: list[Path]) -> None:
    print(f"Trace files: {', '.join(f.name for f in files)}\n")
    m = report["model_calls"]
    print(
        f"Model calls     {m['count']} ({m['errors']} errors, {m['with_retries']} needed retries)"
    )
    print(f"  latency       p50 {m['latency_ms_p50']} ms · p95 {m['latency_ms_p95']} ms")
    print(f"  tokens/call   {m['input_tokens_avg']} in · {m['output_tokens_avg']} out")
    if m["paid_tier_usd_per_call"] is not None:
        print(
            f"  paid tier     ${m['paid_tier_usd_per_call']:.5f} per call · "
            f"${m['paid_tier_usd_total']:.3f} total (actual: $0, free tier)"
        )
    c = report["cache"]
    if c["lookups"]:
        print(f"Cache           {c['hits']}/{c['lookups']} hits ({c['hit_rate']:.0%})")
    e = report["embeddings"]
    if e["requests"]:
        print(f"Embeddings      {e['requests']} requests · {e['tokens']} tokens")
    if "eligibility_pairs" in report:
        p = report["eligibility_pairs"]
        print(
            f"Eligibility     {p['count']} pairs · {p['decided_by_age_sex']} by age/sex "
            f"(no model call) · {p['from_cache']} from cache · p50 {p['latency_ms_p50']} ms"
        )
    if "agent_runs" in report:
        a = report["agent_runs"]
        print(
            f"Agent runs      {a['count']} · p50 {a['seconds_p50']} s · p95 {a['seconds_p95']} s"
            f" · {a['model_calls_per_run']} new model calls · ${a['paid_tier_usd_per_run']:.4f}"
            " per patient (paid tier)"
        )
        print("  step p50 ms   " + " · ".join(f"{k} {v}" for k, v in a["step_ms_p50"].items()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, action="append")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)

    files = sorted(TRACE_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
    if args.file:
        files = args.file
    elif not args.all:
        files = files[-1:]
    if not files:
        print("No trace files yet: run an eval script or the agent first.")
        return
    report = summarize(load_spans(files))
    print_report(report, files)
    out = DATA_DIR / "eval" / "trace_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"files": [f.name for f in files], **report}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
