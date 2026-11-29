# Clinical-trial matching agent

**An AI agent that matches patients to clinical trials, criterion by criterion, with evidence,
and proves its quality on a public benchmark.**
`LangGraph` · `Gemini` · `Azure AI Foundry` · `Qdrant` · `MCP` · `FastAPI` · `Docker` · `Azure Container Apps`

> ⚠️ Research and portfolio demo. Uses **synthetic and benchmark patients only**.
> Not medical advice and not for clinical use.
>
> 🚧 Work in progress. Sections marked ⏳ are filled in as the project is built.

---

## C — Context

Many clinical trials struggle to recruit enough patients. Matching one patient to trials means
reading long free-text eligibility criteria, inclusion and exclusion, trial by trial.

This agent takes a patient summary and:
1. extracts the patient's key facts,
2. finds candidate trials (hybrid search over trial records, plus live ClinicalTrials.gov),
3. checks **every criterion**: *met / not met / unknown*, with an evidence quote,
4. ranks trials and explains why, citing the trial ID and criterion,
5. sends uncertain criteria to a human-review queue.

Quality is measured on the **TREC Clinical Trials 2022** benchmark: 50 synthetic patients with
expert relevance judgments (eligible / excluded / not relevant).

## A — Action

| Layer | What and why | Status |
|---|---|---|
| Data | ClinicalTrials.gov API v2 client with on-disk cache; TREC 2022 topics + judgments | ✅ Session 1 |
| Models | Provider-agnostic wrapper: Gemini (chat, free tier) and Azure AI Foundry `text-embedding-3-large` (embeddings) | ✅ Session 1 |
| Ingestion | Own parser for the raw TREC trial XML (resumable, checksum-verified download); judged trials → Parquet; criteria cleaned and split into inclusion / exclusion rules | ✅ Session 2 |
| Retrieval | Keyword (BM25), meaning (Azure `text-embedding-3-large`, 1024 dims) and hybrid (RRF) search, evaluated on TREC; resumable embedding of 26,585 trials (≈ 5.4M tokens) | ✅ Session 3 |
| Eligibility | Age/sex checked in code first; Gemini judges each text rule (satisfied / violated / unknown) with pydantic-validated JSON; code computes the final label; every answer cached, quota-safe and resumable | ✅ Session 4 |
| Agent | LangGraph workflow (understand → retrieve → check → rank): Gemini rewrites the note into likely diagnoses, hybrid search, rule checks, human-review flag; benchmark or live ClinicalTrials.gov search | ✅ Session 5 |
| MCP | MCP server (official SDK 2.x, stdio): 4 tools (`understand_patient`, `search_trials`, `check_eligibility`, `match_trials`) with typed outputs + a `trial://{nct_id}` resource; works in Claude Desktop, VS Code, Cursor | ✅ Session 6 |
| Ops | OpenTelemetry tracing of every agent step, model call and embedding (tokens, latency, cache hits, retries); cost/latency report; eval gate in CI that fails on stale or regressed results without calling any model | ✅ Session 7 |
| Serving | FastAPI web API + demo page (live ClinicalTrials.gov search), daily and per-visitor request limits to protect the free model quota; slim Docker image built and pushed to GHCR by GitHub Actions after tests and the eval gate pass; Azure Container Apps (scale to zero) | ✅ Session 8 |

## R — Result

### Retrieval (Session 3)

Mean over the 50 TREC 2022 patients. Search space: the 26,585 judged trials (a re-ranking
setting, so scores are higher than official TREC runs over all 375,580 trials).

| Method | nDCG@10 | P@10 | Recall@100 |
|---|---|---|---|
| Keyword (BM25) | 0.329 | 0.250 | 0.211 |
| **Meaning (dense embeddings)** | **0.539** | **0.428** | **0.385** |
| Hybrid (RRF, equal weights) | 0.498 | 0.358 | 0.340 |

- Patients are described by symptoms, trials by diagnoses; embeddings bridge part of that gap,
  word matching cannot.
- Hybrid did **not** beat dense: with equal weights, the much weaker keyword ranking pulls the
  stronger one down. Dense is the default; hybrid is re-tested after LLM query rewriting.
- A patient has ~140 relevant trials on average, so Recall@100 cannot reach 1.0 (ceiling ≈ 0.7).

### Eligibility checking (Session 4)

Top 10 dense results for each of the 50 patients = 500 patient–trial pairs, checked with
`gemini-3.5-flash-lite` (free tier). 86 pairs were decided by the age/sex check in code with no
model call; 0 malformed model answers.

**Re-ranking the top 10 by verdict** (eligible → excluded → not relevant):

| | Search only | + rule checker | Change |
|---|---|---|---|
| nDCG@5 | 0.559 | **0.669** | +20% |
| P@5 | 0.448 | **0.568** | +27% |
| nDCG@10 | 0.539 | **0.580** | +8% |
| P@10 | 0.428 | 0.428 | — (same 10 trials, only re-ordered) |

**Label accuracy against the expert judgments** (3 classes): accuracy 0.61, macro-F1 0.59.

| Expert label ↓ / predicted → | eligible | excluded | not relevant |
|---|---|---|---|
| eligible (214) | **162** | 44 | 8 |
| excluded (100) | 25 | **69** | 6 |
| not relevant (186) | 42 | 70 | **74** |

- Eligible trials: recall 0.76, precision 0.71, the class that matters most to a patient.
- Main error: 70 "not relevant" trials predicted "excluded". TREC uses *excluded* for "right
  condition, patient doesn't qualify", while a failed age/sex check here marks *any* trial
  excluded. For the patient both mean "not for you", which is why re-ranking still helps.
- Unknown rules (information missing from the patient note) count as "not violated", so some
  trials are called eligible too optimistically. A candidate for a human-review flag (Session 5).

### Agent and query rewriting (Session 5)

Patient notes describe symptoms; trials are indexed by diagnoses. The agent first asks Gemini
for the likely diagnoses and a registry-style search line, then searches with that.

| Search (50 patients) | nDCG@10 | P@10 | Recall@100 |
|---|---|---|---|
| Dense on raw note (Session 3 best) | 0.539 | 0.428 | 0.385 |
| Dense on rewrite | 0.626 | 0.500 | 0.445 |
| Dense, note + rewrite fused | 0.616 | 0.488 | 0.434 |
| Keyword (BM25) on rewrite | 0.612 | 0.476 | 0.443 |
| **Hybrid on rewrite** (BM25 + fused dense, RRF) | **0.656** | **0.530** | **0.456** |

- Rewriting lifts nDCG@10 by 22% and P@10 by 24% over the Session 3 baseline.
- Keyword search nearly doubles (0.329 → 0.612) once the query contains diagnosis words, so
  hybrid search now beats dense alone, as predicted in Session 3. Hybrid is the agent's default.
- Example: a note about a 19-year-old with a "baby face", infantile testes and no sense of
  smell is rewritten to *Kallmann syndrome, hypogonadotropic hypogonadism*.
- The review flag (≥ half the rules unknown) caught a trial the checker called eligible but the
  experts excluded: it needed tests the note doesn't mention.
- Known issue: rules that are alternatives ("one of the following groups") are sometimes marked
  violated one by one. Prompt v2 addresses this and is evaluated against v1 on the same 500 pairs.

Known limitation: a few trials have a heading such as "Eligibility" stored as rule 1;
the checker marks it satisfied or unknown, so it doesn't change labels.

⏳ Still to come: cost and latency per patient, open-weight vs proprietary
model comparison, live demo link.

## L — Learning

⏳ Drawn from [`docs/LEARNINGS.md`](docs/LEARNINGS.md).

---

## Run it yourself (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
copy .env.example .env      # then fill in the keys
python -m pytest -q

python -m scripts.smoke_test_models
python -m scripts.explore_ctgov
python -m scripts.explore_trec
python -m scripts.ingest_trec_corpus     # downloads ~1.8 GB once
python -m scripts.embed_trials           # Azure embeddings, resumable
python -m scripts.eval_retrieval
python -m scripts.eval_eligibility       # ~500 Gemini calls, resumable across days
python -m scripts.eval_query_rewrite     # 50 Gemini calls
python -m scripts.run_agent --topic 1    # or: --file note.txt --live --location Switzerland
python -m scripts.mcp_smoke              # starts the MCP server and calls it
python -m scripts.trace_report           # cost + latency from the newest trace
python -m scripts.eval_gate              # the CI quality gate
```

## Web demo (FastAPI + Docker + Azure)

The deployed demo uses **live** ClinicalTrials.gov search, so the container needs no
benchmark data (the TREC index stays local for evaluation).

```powershell
# local, without Docker
python -m uvicorn trialmatch.api:app --port 8000        # open http://localhost:8000

# local, with Docker
docker build -t trial-match-agent .
docker run --rm -p 8000:8000 --env-file .env trial-match-agent
```

- `POST /api/match` with `{"note": "...", "location": "Switzerland", "k": 5}` returns ranked
  trials with reasons; interactive API docs at `/docs`.
- Protection for the free model tier: max 60 requests a day and 5 per visitor per 10 minutes
  (`MAX_REQUESTS_PER_DAY`, `MAX_REQUESTS_PER_VISITOR`), note length 30–4,000 characters, k ≤ 5.
- Every push to `main` that passes tests and the eval gate publishes
  `ghcr.io/abhirajgm1924-sys/trial-match-agent:<sha>` and `:latest`.
- Deploy or update on Azure Container Apps from Azure Cloud Shell:
  `bash deploy/azure_containerapp.sh` (first time asks for the Gemini key and stores it as an
  Azure secret; later runs take an image tag). Min replicas 0, so it costs ~nothing when idle.

## Observability and quality gate

- **Tracing:** every script and the MCP server write OpenTelemetry spans to `data/traces/`
  (agent steps, model calls with input/output tokens, embeddings, cache hits, retries).
  `python -m scripts.trace_report` turns them into latency percentiles, tokens per call,
  cache hit rate and cost per patient at paid-tier prices. Swapping the file exporter for an
  OTLP exporter sends the same spans to Azure Monitor, Jaeger or Langfuse.
- **Eval gate:** each complete evaluation writes its scores to `evals/results/` with a
  fingerprint of the prompts and search code it measured. CI runs `python -m scripts.eval_gate`:
  editing a prompt without re-running the evaluation (stale), or scores below the floors in
  `evals/thresholds.json` (regression), fail the build. No API keys or model calls in CI.

## Use it from Claude Desktop (MCP)

The agent's tools are available to any MCP client. In Claude Desktop, open the config file
(`%APPDATA%\Claude\claude_desktop_config.json` on Windows) and add:

```json
{
  "mcpServers": {
    "trial-match": {
      "command": "C:\\dev\\trial-match-agent\\.venv\\Scripts\\python.exe",
      "args": ["-m", "trialmatch.mcp_server"],
      "env": { "PYTHONPATH": "C:\\dev\\trial-match-agent" }
    }
  }
}
```

Restart Claude Desktop, then ask for example: *"Use trial-match to find trials for this patient:
…"*. Test without a client: `python -m scripts.mcp_smoke`.

| Tool | What it does |
|---|---|
| `understand_patient` | note → likely diagnoses, key findings, search line |
| `search_trials` | note → candidate trials (`source`: benchmark index or live ClinicalTrials.gov, optional country) |
| `check_eligibility` | note + NCT ID → eligible / excluded / not relevant, violated rules, review flag |
| `match_trials` | the full agent: search, check, rank, flag for human review |
| `trial://{nct_id}` (resource) | trial details with numbered eligibility rules |

All tools are read-only, return typed JSON, and report a used-up model quota as a clear error.

## Data sources and licences

- **ClinicalTrials.gov** (U.S. National Library of Medicine), via the public API v2; see its
  [terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions).
- **TREC 2022 Clinical Trials track** (NIST) topics and relevance judgments;
  see [trec-cds.org](https://www.trec-cds.org/2022.html).
