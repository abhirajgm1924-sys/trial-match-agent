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
| Eligibility | Criterion-level checks with structured outputs, evaluated on TREC | ⏳ |
| Agent | LangGraph orchestration, live API tool, human-review flag | ⏳ |
| MCP | Tools exposed as an MCP server | ⏳ |
| Ops | Tracing, cost and latency report, evaluation gate in CI | ⏳ |
| Serving | FastAPI + Streamlit, Docker, Terraform, Azure Container Apps | ⏳ |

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

⏳ Still to come: eligibility accuracy, cost and latency per patient, open-weight vs proprietary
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
```

## Data sources and licences

- **ClinicalTrials.gov** (U.S. National Library of Medicine), via the public API v2; see its
  [terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions).
- **TREC 2022 Clinical Trials track** (NIST) topics and relevance judgments;
  see [trec-cds.org](https://www.trec-cds.org/2022.html).