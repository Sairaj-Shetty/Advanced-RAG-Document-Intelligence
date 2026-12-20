# RAG Document Intelligence Platform

A production-style **Retrieval-Augmented Generation** platform: ingest PDF/DOCX/TXT/CSV
documents, chunk and embed them into a persistent vector store, retrieve evidence with a
**hybrid (dense + full-text) pipeline**, rerank it with a cross-encoder, and answer
questions **grounded in real citations** (document, page, section, excerpt) — or explicitly
refuse when the evidence is insufficient.

Built with **FastAPI + PostgreSQL + ChromaDB + Streamlit**, real local ONNX models
(all-MiniLM-L6-v2 embeddings, ms-marco-MiniLM-L-6-v2 reranker), and a fully executed
evaluation framework (no invented scores anywhere in this repository).

---

## Features

| Area | What is implemented |
|---|---|
| **Ingestion** | PDF / DOCX / TXT / CSV validation (extension + magic bytes), SHA-256 de-duplication per owner, page-level metadata (form-feeds, PDF pages, DOCX sections), CSV row/column summaries, NUL-byte sanitising, background indexing with status polling |
| **Chunking** | Four pluggable strategies — `fixed`, `recursive` (hierarchical separators), `structure` (heading-aware), plus overlap variants — with metadata preservation (document, page range, section, char offsets, token count) |
| **Embeddings & store** | Real ONNX all-MiniLM-L6-v2 (384-dim, local, no external API), persisted in **ChromaDB**; CRUD + owner/document filtering; stale-id pruning on re-index |
| **Retrieval** | Dense vector search + PostgreSQL FTS (`ts_rank_cd`, GIN index, OR-rewritten tsquery) fused with **Reciprocal Rank Fusion**, then cross-encoder **reranking** with thresholds; presets `dense / keyword / hybrid / hybrid_rerank`; one-request **config comparison** |
| **Generation** | Pluggable LLM (`openai`-compatible endpoint via env, or a deterministic **extractive** engine for offline use/tests); evidence blocks `[E1…]`; **citation validation** (unknown keys dropped); **no-answer handling** with coverage/presence thresholds; query rewriting |
| **Conversations** | Multi-turn history, strict **per-owner isolation** (cross-owner access returns not-found), history trimming |
| **Analysis** | Summarise (extractive MMR), compare documents (shared topics, key points, **potential conflicts** labelled heuristic), dates/years/acronyms/name extraction with grounding refs |
| **Evaluation** | 36-question labelled dataset over the public corpus; executed runs comparing **4 configurations** (2 chunking strategies × retrieval presets incl. rerank); metrics: P@k, R@k, hit@k, doc-recall, faithfulness, answer relevance, citation correctness, abstention accuracy, latency p50/p95; JSON + Markdown reports |
| **API** | FastAPI REST under `/api/v1`, OpenAPI at `/api/openapi.json`, API-key opt-in, owner header isolation, uniform error envelope |
| **Frontend** | Clean Streamlit app with the 7 required pages (Overview, Document Library, Upload & Index, Ask Documents, Document Comparison, Evaluation Dashboard, Settings) |
| **Tests** | 127 pytest tests: unit + integration + e2e against real PostgreSQL, real Chroma, real models; LLM mocked where appropriate |

---

## Architecture (short)

```
                 ┌────────────────────────────────────────────────────────┐
                 │                  Streamlit frontend                    │
                 │   Overview · Library · Upload · Ask · Compare · Eval   │
                 └──────────────────────────┬─────────────────────────────┘
                                            │ HTTP (server-side httpx → API_BASE)
                 ┌──────────────────────────▼─────────────────────────────┐
                 │                    FastAPI (REST)                      │
                 │   /documents /search /ask /conversations /analysis     │
                 └───┬───────────────┬────────────────┬───────────────────┘
                     │               │                │
        ┌────────────▼───┐   ┌───────▼────────┐   ┌───▼─────────────────┐
        │  PostgreSQL     │   │   ChromaDB     │   │  LLM provider       │
        │  documents,     │   │   vectors +    │   │  openai-compatible  │
        │  chunks (tsv+   │   │   chunk meta   │   │  or extractive      │
        │  GIN), convos,  │   │   (persisted)  │   │  (deterministic)    │
        │  eval runs      │   └───────▲────────┘   └───▲─────────────────┘
        └────────────▲───┘           │                │
                     │        ┌──────┴────────────────┴──────┐
                     │        │  Ingestion → Chunking → ONNX │
                     │        │  embeddings → Hybrid retrieve│
                     │        │  → RRF → Cross-encoder rerank│
                     │        │  → Grounded answer + cites   │
                     └────────┴──────────────────────────────┘
```

Data flow for `POST /ask`: rewrite query → dense (Chroma) + keyword (Postgres FTS) →
RRF fusion → cross-encoder rerank → threshold filters → evidence blocks → extractive/LLM
answer → citation validation → response (or `INSUFFICIENT EVIDENCE`).

Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/SCHEMA.md`](docs/SCHEMA.md),
[`docs/API.md`](docs/API.md), [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## Repository layout

```
src/ragdoc/            application package (config, db, ingestion, chunking,
                       embeddings, vectorstore, retrieval, generation,
                       conversation, analysis, evaluation, api)
alembic/               DB migrations (initial schema incl. generated tsv + GIN)
frontend/              Streamlit app (app.py + pages/)
scripts/               download_models, fetch_corpus, pg_dev_server,
                       ingest_corpus, run_evaluation, validate_dataset
tests/                 pytest suite (unit, integration, e2e)
data/corpus/           11 public documents + manifest.json (URLs, licences)
data/eval/dataset/     rag_eval_v1.jsonl (36 labelled questions)
data/eval/results/     executed evaluation reports (JSON + Markdown)
models/                downloaded ONNX models (gitignored — see setup)
docs/                  architecture, schema, API, evaluation, Windows setup
```

---

## Setup

### 0. Requirements

- Python **3.11+** (3.11.x recommended)
- ~500 MB disk for models + corpus; no GPU needed
- PostgreSQL is **not required** locally: the dev server uses an embedded
  PostgreSQL (`pgserver` wheel). Production uses the Docker Compose service.

### 1. Clone & virtualenv (macOS/Linux)

```bash
git clone https://github.com/Sairaj-Shetty/RAG-document.git
cd RAG-document
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### 1b. Windows (PowerShell) — full guide in [`docs/SETUP_WINDOWS.md`](docs/SETUP_WINDOWS.md)

```powershell
git clone https://github.com/Sairaj-Shetty/RAG-document.git
cd RAG-document
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### 2. Environment variables

Copy the template and adjust as needed:

```bash
cp .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `DATABASE_URL` | prod | SQLAlchemy URL, e.g. `postgresql+psycopg://user:pass@db:5432/ragdoc`. Locally the dev server writes `data/pg_uri` (needs the `+psycopg` driver prefix when re-used) |
| `CHROMA_DIR` | no | Chroma persistence dir (default `./data/chroma`) |
| `UPLOAD_DIR` | no | Stored original files (default `./data/uploads`) |
| `EMBEDDING_MODEL_DIR` / `RERANKER_MODEL_DIR` | no | Model paths (defaults under `./models`) |
| `LLM_PROVIDER` | no | `extractive` (default, offline) or `openai` |
| `OPENAI_API_KEY` | with `openai` | Secret key — never committed |
| `OPENAI_BASE_URL` / `OPENAI_MODEL` | no | Any OpenAI-compatible endpoint/model |
| `API_KEY` | no | If set, REST calls must send `X-API-Key` |
| `DEFAULT_OWNER` | no | Owner id when `X-Owner-Id` header is absent |
| `TOP_K`, `MIN_DENSE_SIMILARITY`, `MIN_RERANK_SCORE`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, … | no | Retrieval/chunking tuning (see `.env.example`) |

All secrets live only in `.env` / process environment (git-ignored).

### 3. Download the models (real weights, ~175 MB, from npm tarballs)

```bash
python scripts/download_models.py          # verifies sha256, extracts ONNX models
```

### 4. Corpus

The 11 public documents (IETF RFCs, USEPA HEM4 report, NASA GFR papers, a CSV dataset,
an Anaconda guide) are **already in the repo** under `data/corpus/files/` with provenance
(URL, title, retrieval date, licence) in `data/corpus/manifest.json`.

To re-fetch or verify them:

```bash
python scripts/fetch_corpus.py            # downloads + writes manifest
python scripts/fetch_corpus.py --verify   # checks sha256 of existing files
```

### 5. Database + migrations + ingest

```bash
# dev PostgreSQL (embedded, no system install): writes data/pg_uri
python scripts/pg_dev_server.py &

# apply schema
export DATABASE_URL="$(cat data/pg_uri | sed 's|postgresql://|postgresql+psycopg://|')"
alembic upgrade head

# index the corpus (validates, hashes, chunks, embeds, persists)
python scripts/ingest_corpus.py
```

---

## Start commands

```bash
# terminal 1 — REST API (http://127.0.0.1:8000, OpenAPI at /api/openapi.json)
export DATABASE_URL="$(cat data/pg_uri | sed 's|postgresql://|postgresql+psycopg://|')"
uvicorn ragdoc.api.app:app --host 0.0.0.0 --port 8000

# terminal 2 — Streamlit frontend (http://127.0.0.1:8501)
export RAGDOC_API_URL=http://127.0.0.1:8000
streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

Docker (production-style):

```bash
docker compose up --build     # postgres + api + frontend (see docker-compose.yml)
```

## Test commands

```bash
pytest -q                      # full suite (starts an embedded PostgreSQL automatically)
pytest -q -m "not integration" # skip slower integration/e2e tests
pytest tests/test_retrieval.py -q          # one module
python scripts/validate_dataset.py        # anchors vs. indexed corpus
```

The suite uses a **real** PostgreSQL (pgserver), **real** Chroma, **real** ONNX models;
only the LLM is mocked (`MockLLMProvider`) where a network call would be needed.

## Evaluation (executed)

```bash
python scripts/run_evaluation.py --name my-run       # full matrix (4 configs)
python scripts/run_evaluation.py --configs recursive_hybrid_rerank
```

Reports are written to `data/eval/results/<name>.json` and `.md`. Every number in
`docs/EVALUATION.md` and the repo comes from one of these executed runs — nothing is
hard-coded. The dataset is `data/eval/dataset/rag_eval_v1.jsonl` (36 questions, document +
page + phrase anchors, 4 deliberately unanswerable).

---

## Manual test checklist

1. `python scripts/pg_dev_server.py` → `alembic upgrade head` → `python scripts/ingest_corpus.py`
   → `Indexed: 11  skipped: 0  failed: 0`.
2. `uvicorn ragdoc.api.app:app --port 8000` → `curl localhost:8000/api/v1/health`
   → `"status": "ok"`, `database: true`, `embedding_model_ready: true`.
3. `streamlit run frontend/app.py` → **Overview** shows backend/health metrics.
4. **Upload & Index** → upload a small `.txt` → status flips `uploaded → processing → indexed`
   (refresh); upload the same file again → “duplicate detected”.
5. **Document Library** → browse chunks with page/section; “Re-index with current settings”
   succeeds; delete a document and confirm it disappears from search.
6. **Ask Documents** → ask *"How large a datagram must every host accept?"* →
   answer with `[E1]`-style citations showing filename + page + excerpt; expand
   “Retrieved evidence” and “Retrieval diagnostics” (dense/keyword hits, timings).
7. **Ask Documents** → ask an unanswerable question (*“chocolate croissant recipe?”*) →
   `INSUFFICIENT EVIDENCE` banner, no citations.
8. **Ask Documents** → create a conversation, ask two follow-ups, reload history;
   switch `Owner id` in **Settings** and confirm documents/conversations are not visible.
9. **Document Comparison** → pick two documents → shared topics / key points / conflicts tabs;
   Summarise and Extract dates/years/acronyms run and cite locations.
10. **Evaluation Dashboard** → tick two configs → **Run evaluation** → table of measured
    metrics appears; drill into per-question results (lowest-recall questions listed).
11. **Settings** → change backend URL/owner → pages react; effective config JSON visible;
    no secret values exposed.
12. `pytest -q` → all tests pass.

---

## Licence & data provenance

Code in this repository is provided for the project submission. Corpus documents remain
under their original public licences (IETF Trust / RFC text, US public domain government
work, etc.) — see `data/corpus/manifest.json` for per-document URLs, retrieval dates and
licence notes. Models: all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2 (Apache-2.0), used via
local ONNX runtimes.
