# Architecture

## Goals

- Real RAG pipeline end-to-end: validated ingestion → metadata-preserving chunking →
  real embeddings → persistent hybrid retrieval → reranking → grounded answers with
  validated citations and honest abstention.
- Production-style separation of concerns: domain services are independent of FastAPI,
  so the same code paths serve the REST API, the evaluation runner and the tests.
- Determinism where it matters: the offline extractive engine makes evaluation and
  tests reproducible without external LLM calls; any LLM usage is pluggable and
  clearly labelled.

## Component map

```
src/ragdoc/
├── config.py           Settings (env-driven, pydantic), secrets never serialised
├── logging_conf.py     structured logging setup
├── db/
│   ├── models.py       SQLAlchemy2 models (documents, chunks, conversations,
│   │                   messages, eval_runs, eval_results) + generated tsv column
│   └── session.py      engine/session factory, create_all for tests
├── ingestion/
│   ├── validators.py   extension + magic-byte + size + NUL checks
│   ├── hashing.py      SHA-256 (per-owner de-duplication)
│   ├── extractors.py   PDF (PyMuPDF), DOCX (python-docx), TXT (form-feed pages),
│   │                   CSV (row/column summary + batching), NUL sanitising
│   └── pipeline.py     register_upload → extract → chunk → embed → persist;
│                       failure path = rollback + committed FAILED marker;
│                       delete_document removes rows, vectors and files
├── chunking/
│   ├── base.py         ChunkingConfig, FlatDoc (page mapping), offsets
│   ├── fixed.py        size/overlap windows
│   ├── recursive.py    hierarchical separators, contiguous spans, overlap tails
│   ├── structure.py    heading-aware sections (Markdown / RFC numbered / DOCX)
│   └── factory.py      strategy registry + validation
├── embeddings/onnx_minilm.py   local ONNX MiniLM: tokenize → mean-pool → L2
├── vectorstore/chroma_store.py Chroma wrapper: upsert_and_prune, filters,
│                               owner scoping, delete, reset
├── retrieval/
│   ├── keyword.py      Postgres FTS: ts_rank_cd + OR-rewritten websearch tsquery
│   ├── fusion.py       Reciprocal Rank Fusion (parameter-free score mixing)
│   ├── reranker.py     cross-encoder (ms-marco MiniLM ONNX), sigmoid scores
│   ├── pipeline.py     dense → keyword → RRF → rerank → thresholds; presets
│   └── types.py        RetrievalResult / RetrievedChunk
├── generation/
│   ├── answering.py    GroundedAnswerer: extractive engine + LLM engine,
│   │                   evidence blocks, citation validation, abstention policy
│   ├── llm.py          OpenAI-compatible provider (httpx), MockLLMProvider,
│   │                   ExtractiveProvider marker
│   ├── prompts.py      system/user prompts (evidence + citation contract)
│   ├── rewriting.py    optional query rewriting for retrieval
│   └── context.py      EvidenceBlock building/rendering
├── conversation/manager.py   per-owner CRUD + history trimming
├── analysis/           summarize (MMR extractive), compare (embedding alignment),
│                       conflicts (heuristic, labelled), entities (dates/years/
│                       acronyms/units with grounding refs)
├── evaluation/
│   ├── dataset.py      JSONL loader + Anchor/EvalQuestion models
│   ├── metrics.py      P@k/R@k/hit/doc-recall, faithfulness, answer relevance,
│   │                   citation correctness, abstention accuracy, latency
│   ├── runner.py       reindex-per-config → execute questions → aggregate → persist
│   ├── report.py       JSON + Markdown report writers
│   └── judge.py        optional LLM judge (documented as not executed by default)
└── api/                FastAPI app, routers, schemas, error envelope, deps
```

## Key decisions

1. **Embeddings are computed by us, not by Chroma.** We pass explicit vectors with
   chunk metadata; Chroma is a pure ANN index. This keeps the embedding runtime
   (ONNX, local) swappable and makes filtering by `owner_id`/`document_id` explicit.

2. **Chunk text lives in PostgreSQL; vectors live in Chroma.** Retrieval flow:
   Chroma/FTS return `chunk_id`s → authoritative rows (text, pages, sections) are
   loaded from Postgres → fusion/rerank operate on real rows. Deleting a document
   removes both sides in one service call.

3. **Keyword stage = Postgres FTS, not a Python BM25 index.** A generated
   `tsv` column (`to_tsvector('english', text)`, `ALWAYS` generated) with a GIN index
   means keyword search survives restarts with zero sync code. The parsed
   `websearch_to_tsquery` output is rewritten `& → |` so natural questions don't
   require every term in one chunk; ranking still favours multi-term matches via
   `ts_rank_cd`.

4. **RRF instead of score interpolation.** Cosine similarity and `ts_rank_cd` are not
   comparable scales; Reciprocal Rank Fusion mixes rankings without calibration.

5. **Citation contract.** Evidence blocks are keyed `E1…En`. The extractive engine
   cites by construction; LLM-emitted keys are validated against the actual block set
   (unknown keys stripped, noted in the response). Citations carry document id,
   filename, page range, section, excerpt — every claim maps back to a stored chunk.

6. **Abstention policy (extractive engine).** Two guards before an answer is allowed:
   - *term presence*: ≥ 50 % of the question's content terms must appear somewhere in
     the retrieved evidence;
   - *sentence coverage*: the best evidence sentence must cover ≥ 45 % of the
     idf-weighted terms that are present.
   Otherwise the response is `INSUFFICIENT EVIDENCE` with the measured reason. This is
   why unanswerable dataset questions are refused without fabricated references.

7. **Failure handling.** `process_document` wraps a transaction per document: any
   error rolls back partial rows, then a fresh committed `FAILED` marker with the
   error text is written (retry-safe). Vector pruning happens only after the DB
   flush succeeds, so PG and Chroma can't diverge mid-flight.

8. **Owner isolation.** Every read/write (documents, chunks, conversations, search,
   ask) is filtered by `owner_id` (header `X-Owner-Id`, default from env). Missing
   resources for another owner are reported as not-found, never as forbidden-with-detail.

9. **Evaluation re-indexes per configuration.** Chunking strategies change chunk ids
   and boundaries; the runner therefore re-processes all documents with the spec's
   chunking immediately before evaluating that config, so each configuration is
   measured against its own index (regression-tested by comparing per-question
   retrieved chunk ids across configs).

## Request lifecycle (`POST /api/v1/ask`)

1. Validate body (blank questions rejected at schema level), resolve owner, API key.
2. Load conversation (if given) — owner check inside `ConversationManager`.
3. Optional query rewriting (LLM or deterministic fallback).
4. `RetrievalPipeline.retrieve`: embed query (ONNX) → Chroma top-N (dense) and
   Postgres FTS top-N (keyword) → RRF → load rows → cross-encoder rerank (if preset)
   → threshold filters → `top_k` cut.
5. `GroundedAnswerer`: build evidence blocks → extractive or LLM composition →
   citation validation → abstention policy.
6. Persist user + assistant messages (JSON citations/retrieval summary) when the
   conversation is set; return answer, citations, evidence, retrieval diagnostics,
   timings.

## Frontend ↔ backend

The Streamlit app never calls the browser to reach the API: pages use a server-side
`httpx` client (`frontend/api_client.py`) against `RAGDOC_API_URL`
(default `http://127.0.0.1:8000`). This works unchanged behind a reverse proxy and
keeps any API key/owner header server-side.

## Operational notes

- **Dev**: embedded PostgreSQL (`scripts/pg_dev_server.py`), SQLite-free — the real
  dialect is used everywhere, including tests (pgserver).
- **Prod**: `docker-compose.yml` runs `postgres:16`, the API (uvicorn) and the
  frontend (streamlit), with health checks and a volume for Chroma/uploads.
- **Secrets**: only via environment (`.env` is git-ignored); `/api/v1/settings`
  never returns secret values.
