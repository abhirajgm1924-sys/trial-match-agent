"""Run the trial-matching agent for one patient.

    python -m scripts.run_agent --topic 1                       # benchmark patient, scored
    python -m scripts.run_agent --topic 1 --live --location Switzerland
    python -m scripts.run_agent --file my_patient.txt --live    # your own synthetic note

Research demo on synthetic data. Not medical advice, not for clinical practice.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from trialmatch.agent import run_agent
from trialmatch.config import DATA_DIR, get_settings
from trialmatch.llm import QuotaExhausted
from trialmatch.tools import SEARCH_MODES, make_tools
from trialmatch.tracing import setup_tracing
from trialmatch.trec import load_qrels, load_topics

GOLD = {2: "eligible", 1: "excluded", 0: "not relevant"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--topic", help="TREC 2022 patient number (1-50)")
    source.add_argument("--file", type=Path, help="text file with a synthetic patient note")
    parser.add_argument("--live", action="store_true", help="search ClinicalTrials.gov instead")
    parser.add_argument("--location", default=None, help="country for live search")
    parser.add_argument("--mode", choices=SEARCH_MODES, default="hybrid")
    parser.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)

    trace_file = setup_tracing("agent")
    settings = get_settings()
    if args.model:
        settings = dataclasses.replace(settings, chat_model=args.model)
    patient = load_topics()[args.topic] if args.topic else args.file.read_text(encoding="utf-8")
    gold = {}
    if args.topic and not args.live:
        gold = {q.nct_id: q.relevance for q in load_qrels() if q.topic_id == args.topic}

    tools = make_tools(
        settings, live=args.live, location=args.location, mode=args.mode, prompt=args.prompt
    )
    started = time.time()
    try:
        state = run_agent(tools, patient, k=args.k)
    except QuotaExhausted:
        print("Daily model quota reached; answers so far are cached. Re-run after ~09:00.")
        return

    print("\nPATIENT:", " ".join(patient.split())[:300], "...")
    profile = state["profile"]
    print(f"\nLikely: {', '.join(profile['likely_conditions'])}")
    print(f"Query:  {profile['search_query']}")
    print("\nSteps:", " → ".join(state["log"]))
    print(f"\n{'#':>2}  {'label':<12} {'review':<6} {'trial':<12} title")
    for r in state["results"]:
        flag = "yes" if r["needs_review"] else ""
        expert = f"  [experts: {GOLD[gold.get(r['nct_id'], 0)]}]" if gold else ""
        print(
            f"{r['rank']:>2}  {r['label']:<12} {flag:<6} {r['nct_id']:<12} "
            f"{r['title'][:60]}{expert}"
        )
        print(f"    why: {r['why'][:150]}")
        for rule in r["violated_rules"]:
            print(f"    ✗ {rule[:120]}")
    print(f"\nDone in {time.time() - started:.0f} s. Research demo, not medical advice.")

    out_dir = DATA_DIR / "agent_runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"topic{args.topic}" if args.topic else args.file.stem
    out = out_dir / f"{name}{'_live' if args.live else ''}.json"
    out.write_text(json.dumps({k: v for k, v in state.items() if k != "candidates"}, indent=2))
    print(f"Saved to {out}\nTrace: {trace_file}")


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    main()
