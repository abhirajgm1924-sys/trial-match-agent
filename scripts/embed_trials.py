"""Turn every judged trial into a vector with Azure text-embedding-3-large (resumable).

    python -m scripts.embed_trials

Work is saved in chunks of 1,000 trials under data/index/chunks/, so if it stops (network,
rate limit, laptop sleep) just run it again: finished chunks are skipped.
Final output: data/index/trial_vectors.npy + data/index/trial_ids.json
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from trialmatch.config import DATA_DIR, get_settings
from trialmatch.embeddings import DEFAULT_DIMENSIONS, embed
from trialmatch.search import trial_document

INDEX_DIR = DATA_DIR / "index"
CHUNK_DIR = INDEX_DIR / "chunks"
CHUNK_SIZE = 1000
BATCH_SIZE = 64  # trials per API request
PRICE_PER_MILLION_TOKENS_USD = 0.13  # text-embedding-3-large list price; check Azure pricing


def main() -> None:
    settings = get_settings()
    trials = pd.read_parquet(DATA_DIR / "processed" / "trials.parquet")
    trials = trials.sort_values("nct_id").reset_index(drop=True)
    ids = trials["nct_id"].tolist()
    docs = [trial_document(row) for row in trials.to_dict("records")]
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)

    n_chunks = (len(docs) + CHUNK_SIZE - 1) // CHUNK_SIZE
    tokens_total, started = 0, time.time()
    print(f"{len(docs):,} trials → {n_chunks} chunks of {CHUNK_SIZE}, {DEFAULT_DIMENSIONS} dims")

    for c in range(n_chunks):
        path = CHUNK_DIR / f"chunk_{c:03d}.npy"
        if path.exists():
            continue
        chunk_docs = docs[c * CHUNK_SIZE : (c + 1) * CHUNK_SIZE]
        vectors = []
        for b in range(0, len(chunk_docs), BATCH_SIZE):
            result = embed(chunk_docs[b : b + BATCH_SIZE], settings, DEFAULT_DIMENSIONS)
            vectors.extend(result.vectors)
            tokens_total += result.total_tokens
        np.save(path, np.asarray(vectors, dtype=np.float32))
        elapsed = time.time() - started
        print(
            f"  chunk {c + 1}/{n_chunks} done | tokens this run {tokens_total:,} "
            f"(≈ ${tokens_total / 1e6 * PRICE_PER_MILLION_TOKENS_USD:.2f}) | {elapsed / 60:.1f} min"
        )

    matrix = np.concatenate([np.load(CHUNK_DIR / f"chunk_{c:03d}.npy") for c in range(n_chunks)])
    assert matrix.shape[0] == len(ids), "chunk count mismatch; delete data/index and re-run"
    np.save(INDEX_DIR / "trial_vectors.npy", matrix)
    (INDEX_DIR / "trial_ids.json").write_text(json.dumps(ids))
    print(f"\nSaved {matrix.shape[0]:,} vectors of size {matrix.shape[1]} to {INDEX_DIR}")


if __name__ == "__main__":
    main()
