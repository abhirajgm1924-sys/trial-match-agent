# Clinical Trial Matching Agent

[![ci](https://github.com/abhirajgm1924-sys/trial-match-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/abhirajgm1924-sys/trial-match-agent/actions/workflows/ci.yml)

An AI agent that reads a patient note, finds clinical trials the patient might qualify for,
checks every eligibility rule with evidence, and flags uncertain cases for a human to review.
Evaluated on the public TREC 2022 Clinical Trials benchmark and deployed on Azure.

**Live demo:** https://trialmatch.purpleground-4af8b512.germanywestcentral.azurecontainerapps.io
(free model tier, so requests are limited per day; the first request after a quiet period
takes longer while the container starts)

> Research demo on synthetic data. Not medical advice and not for clinical practice.

![Demo: a synthetic diabetes patient matched to recruiting trials in Germany](docs/images/demo.png)

## Why

Many clinical trials struggle to recruit enough patients, and matching one patient to trials
means reading long free-text inclusion and exclusion criteria for each candidate. This
project automates the first pass: it narrows thousands of trials down to a short, explained
list, and it is explicit about what it could not decide.

## Results

All numbers are means over the 50 patients of the TREC 2022 Clinical Trials track, scored
against expert relevance labels.

![Results on TREC 2022](docs/images/results.png)

**Finding relevant trials** (search space: the 26,585 trials judged by TREC):

| Search | nDCG@10 | P@10 | Recall@100 |
|---|---|---|---|
| Keyword (BM25) on the raw note | 0.329 | 0.250 | 0.211 |
| Dense embeddings on the raw note | 0.539 | 0.428 | 0.385 |
| Dense on the rewritten note | 0.626 | 0.500 | 0.445 |
| **Hybrid (BM25 + dense, RRF) on the rewritten note** | **0.656** | **0.530** | **0.456** |

Patient notes describe symptoms while trials are indexed by diagnoses. Asking the model for
the likely diagnoses first ("baby face, no sense of smell, infantile testes" becomes
*Kallmann syndrome, hypogonadotropic hypogonadism*) improves nDCG@10 by 22%. Keyword search
benefits most (0.329 → 0.612), which is why hybrid search only wins after rewriting.

**Checking eligibility** (top 10 results per patient, 500 patient–trial pairs):

| | Search only | With rule checker |
|---|---|---|
| nDCG@5 | 0.559 | **0.669** (+20%) |
| P@5 (eligible trials in the top 5) | 0.448 | **0.568** (+27%) |

Label accuracy against the experts is 0.61 over three classes (eligible / excluded / not
relevant). For the class that matters most to a patient, *eligible*, recall is 0.76 and
precision 0.71. 86 of the 500 pairs were decided by the age/sex check alone, with no model
call, and the model returned valid structured output for every one of the rest.

## How it works

![Architecture](docs/images/architecture.png)

The agent is a [LangGraph](https://github.com/langchain-ai/langgraph) workflow with four steps:

1. **Understand.** Gemini turns the free-text note into likely diagnoses, key findings and a
   registry-style search line (structured output validated with Pydantic).
2. **Retrieve.** Two sources: hybrid search over the benchmark trials (BM25 plus Azure
   OpenAI `text-embedding-3-large`, merged with reciprocal rank fusion), or recruiting trials
   from the live ClinicalTrials.gov API, filtered by country.
3. **Check.** Age and sex limits are compared in code. Every remaining rule is judged by the
   model as *satisfied*, *violated* or *unknown*, with a short evidence quote. The final label
   is computed by code from those verdicts, so it is transparent and testable.
4. **Rank.** Eligible trials first, then excluded ones. A trial marked eligible where half or
   more of the rules could not be answered from the note is flagged for human review.

A few deliberate choices:

- **A fixed workflow, not a free-roaming agent.** In a medical setting predictable steps are
  easier to test, audit and cost out. The model does the reasoning inside each step.
- **Code where code is enough.** Age and sex are checked without a model call, which is exact
  and free.
- **Built for a free tier.** Every model answer is cached on disk, calls are rate-limited and
  retried on transient errors, and long runs stop cleanly at the daily quota and resume later.

## Tech stack

| Area | Tools |
|---|---|
| Agent and LLM | LangGraph, Gemini 3.5 Flash-Lite (`google-genai`), Pydantic structured output |
| Retrieval | Azure OpenAI embeddings (Azure AI Foundry), BM25 (`rank_bm25`), NumPy, RRF |
| Data | TREC 2022 Clinical Trials, ClinicalTrials.gov API v2, pandas, Parquet |
| Serving | FastAPI, Docker, Azure Container Apps, GitHub Container Registry |
| Integrations | Model Context Protocol server (official Python SDK) |
| Quality and ops | pytest (72 tests), ruff, GitHub Actions, OpenTelemetry tracing, eval gate |

## Getting started

Requires Python 3.11+, a [Gemini API key](https://aistudio.google.com/) (free tier) and, for
the benchmark search only, an Azure OpenAI embedding deployment.

```powershell
git clone https://github.com/abhirajgm1924-sys/trial-match-agent.git
cd trial-match-agent
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
copy .env.example .env              # then add your keys
python -m pytest -q
python -m scripts.smoke_test_models # checks that both models answer
```

### Web app

```powershell
python -m uvicorn trialmatch.api:app --port 8000      # http://localhost:8000

docker build -t trial-match-agent .
docker run --rm -p 8000:8000 --env-file .env trial-match-agent
```

`POST /api/match` with `{"note": "...", "location": "Switzerland", "k": 5}` returns ranked
trials with reasons. Interactive API docs are at `/docs`. The web app uses live
ClinicalTrials.gov search, so it needs no data files.

### Command line

```powershell
python -m scripts.run_agent --topic 1                              # benchmark patient, with expert labels
python -m scripts.run_agent --file note.txt --live --location Germany
```

### Claude Desktop (MCP)

The same tools are available to any MCP client. In Claude Desktop, add this to
`claude_desktop_config.json` (on Windows in `%APPDATA%\Claude\`) and restart:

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

| Tool | What it does |
|---|---|
| `understand_patient` | note → likely diagnoses, key findings, search line |
| `search_trials` | note → candidate trials (benchmark index or live, optional country) |
| `check_eligibility` | note + NCT ID → label, violated rules, review flag |
| `match_trials` | the full agent: search, check, rank, flag for review |
| `trial://{nct_id}` | resource: trial details with numbered eligibility rules |

Test it without a client: `python -m scripts.mcp_smoke`.

## Reproducing the evaluation

```powershell
python -m scripts.ingest_trec_corpus   # download ~1.8 GB once, parse 26,585 judged trials
python -m scripts.embed_trials         # ~5.4M tokens with Azure, about $0.70, resumable
python -m scripts.eval_retrieval       # BM25 vs dense vs hybrid
python -m scripts.eval_query_rewrite   # 50 Gemini calls
python -m scripts.eval_eligibility     # ~410 Gemini calls, resumes across days
python -m scripts.trace_report         # latency, tokens and cost from the last run
```

Ingestion uses its own parser for the raw trial XML, because the standard loader drops age
and sex limits and leaves the condition field empty. The criteria are split into 401,721
individual rules (median 11 per trial).

## Quality gate and observability

- **Eval gate in CI.** Each complete evaluation writes its scores to `evals/results/` together
  with a fingerprint of the prompts and search code it measured. On every push GitHub Actions
  runs `python -m scripts.eval_gate`: changing a prompt without re-running the evaluation, or
  scores below the floors in `evals/thresholds.json`, fail the build. CI needs no API keys and
  makes no model calls.
- **Tracing.** Every agent step, model call and embedding request is recorded as an
  OpenTelemetry span (latency, tokens, cache hits, retries) in `data/traces/`.
  `scripts.trace_report` turns them into latency percentiles and cost per patient at paid-tier
  prices. Swapping the file exporter for OTLP sends the same spans to Azure Monitor or Jaeger.
- **Pipeline.** Lint, format check, tests and the eval gate run on every push; the Docker image
  is built and pushed to GHCR only when they pass.

## Deployment

The image `ghcr.io/abhirajgm1924-sys/trial-match-agent` runs on Azure Container Apps in
Germany West Central with zero minimum replicas, so it costs almost nothing when idle. The
Gemini key is stored as an Azure secret. `deploy/azure_containerapp.sh` creates the
environment and the app on the first run (from Azure Cloud Shell) and rolls out a given image
tag afterwards. The public demo allows 60 requests a day and 5 per visitor per 10 minutes.

## Project structure

```
trialmatch/
  agent.py         LangGraph workflow: understand → retrieve → check → rank
  query.py         patient note → likely diagnoses and search line
  search.py        BM25, dense search, reciprocal rank fusion
  eligibility.py   age/sex check, rule prompt, final label
  tools.py         benchmark and live search, cached model calls
  api.py           FastAPI app and demo page (static/index.html)
  mcp_server.py    MCP tools and resource
  llm.py           Gemini wrapper: retries, rate limiting, caching
  tracing.py       OpenTelemetry setup and JSON-lines exporter
  evalgate.py      fingerprints and thresholds for the CI gate
  corpus.py, criteria.py, ctgov.py, trec.py, metrics.py, patient.py
scripts/           ingestion, embedding, evaluations, agent CLI, reports
tests/             72 tests, all offline (fake models and APIs)
evals/             committed evaluation results and thresholds
deploy/            Azure Container Apps deployment script
```

## Limitations

- **Benchmark setting.** Search runs over the 26,585 trials TREC judged, not all 375,580, so
  scores are higher than full-collection results would be.
- **"One of the following" rules.** Nested lists are flattened, and the model sometimes marks
  each alternative as violated on its own. A second prompt version that addresses this is in
  the code (`--prompt v2`); its evaluation against the same 500 pairs is in progress.
- **Labels.** A failed age/sex check marks any trial as excluded, while TREC uses *excluded*
  only for trials on the right condition. This explains most of the not-relevant/excluded
  confusion.
- **Live search order.** Live results follow ClinicalTrials.gov's own ranking; re-ranking them
  with the embedding model would likely help.
- **Data.** A few trials have a heading such as "Eligibility" stored as rule 1. The checker
  marks it satisfied or unknown, so labels are not affected.
- **Free tier.** Content sent to the free Gemini tier may be used by Google, one more reason
  to use synthetic notes only. English notes only.

## Data and licences

- **ClinicalTrials.gov** (U.S. National Library of Medicine), via the public API v2; see its
  [terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions).
- **TREC 2022 Clinical Trials track** (NIST) topics and relevance judgments; see
  [trec-cds.org](https://www.trec-cds.org/2022.html).

Built by [Abhiraj Pittala](https://github.com/abhirajgm1924-sys).
