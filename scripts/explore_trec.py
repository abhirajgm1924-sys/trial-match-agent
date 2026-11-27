"""First look at the TREC Clinical Trials 2022 benchmark (topics + judgments).

python -m scripts.explore_trec
"""

from __future__ import annotations

from trialmatch.trec import load_qrels, load_topics, summarize_qrels


def main() -> None:
    topics = load_topics()
    print(f"Patient topics: {len(topics)}")
    first_id = sorted(topics, key=int)[0]
    text = topics[first_id]
    print(f"\nTopic {first_id} ({len(text.split())} words, synthetic patient):")
    print(text[:800] + ("..." if len(text) > 800 else ""))

    qrels = load_qrels()
    print("\nJudgments summary:")
    for key, value in summarize_qrels(qrels).items():
        print(f"  {key}: {value}")

    eligible = [q.nct_id for q in qrels if q.topic_id == first_id and q.relevance == 2]
    print(f"\nTopic {first_id}: {len(eligible)} eligible trials, e.g. {eligible[:5]}")


if __name__ == "__main__":
    main()
