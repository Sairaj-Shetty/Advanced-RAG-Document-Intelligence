# REST API

Base URL: `http://127.0.0.1:8000` · OpenAPI JSON: `/api/openapi.json` · Swagger UI: `/docs`
All routes are prefixed with `/api/v1`.

## Conventions

**Headers**

| Header | Purpose |
|---|---|
| `X-Owner-Id` | Tenant id for every resource (falls back to `DEFAULT_OWNER`) |
| `X-API-Key` | Required only when the server has `API_KEY` set |

**Success** — endpoints return the resource JSON directly (lists wrap in
`{items, total, page, page_size}`).

**Errors** — uniform envelope:

```json
{ "error": { "code": "validation_error", "message": "File does not start with a %PDF- header." } }
```

| HTTP | code | when |
|---|---|---|
| 400 | `validation_error` / `bad_request` | domain validation (bad file, bad config name, …) |
| 404 | `not_found` | unknown id **or** a resource owned by another owner |
| 422 | `request_validation_error` | schema violations (blank question, bad enum, missing file) |
| 500 | `internal_error` | unexpected (details only in server logs) |

---

## System

### `GET /api/v1/health`
```json
{
  "status": "ok", "version": "1.0.0", "database": true,
  "embedding_model_ready": true, "reranker_ready": true,
  "llm_provider": "extractive", "vector_store_count": 4742,
  "corpus_documents": 11
}
```

### `GET /api/v1/settings`
Effective, non-secret configuration (chunking, retrieval thresholds, providers,
limits). Secret values are never included.

---

## Documents

### `POST /api/v1/documents/upload` → **202**
`multipart/form-data`: `file` (pdf|docx|txt|csv), optional `source_url`.
Background indexing starts immediately.

```json
{
  "document": { "id": "ab12…", "filename": "notes.txt", "status": "processing", "…": "…" },
  "duplicate": false,
  "warnings": []
}
```
Duplicate SHA-256 (same owner) → `duplicate: true` and the existing document is returned.

### `GET /api/v1/documents?page=1&page_size=50&q=rfc`
Paged list of the owner's documents (`id, filename, doc_type, status, page_count,
chunk_count, byte_size, sha256, source_url, metadata, error_message, …`).

### `GET /api/v1/documents/{id}` — single document.
### `GET /api/v1/documents/{id}/chunks?page=1&page_size=100` — paged chunks
(`chunk_index, text, page_start, page_end, section, char_start, char_end, token_count, metadata`).

### `POST /api/v1/documents/{id}/index`
Synchronous re-index with current settings →
`{document_id, status, chunk_count, warnings}` (404 if unknown/foreign).

### `DELETE /api/v1/documents/{id}` → `{deleted: true, document_id}`
Removes DB rows, Chroma vectors and the stored file.

---

## Retrieval & answers

### `POST /api/v1/search`
```json
{
  "query": "How large a datagram must every host accept?",
  "top_k": 8,
  "retrieval_config": "hybrid_rerank",
  "document_ids": ["optional", "scope"]
}
```
`retrieval_config` ∈ `dense | keyword | hybrid | hybrid_rerank` (422 otherwise).

```json
{
  "query": "…", "config": "hybrid_rerank",
  "candidate_count": 40, "dense_hits": 40, "keyword_hits": 37, "reranked": true,
  "timings_ms": {"dense": 6.1, "keyword": 2.4, "fusion": 0.3, "rerank": 120.0, "total": 129.0},
  "notes": ["…"],
  "chunks": [
    {"chunk_id": "…", "document_id": "rfc0791-…", "filename": "rfc791.txt",
     "page_start": 19, "page_end": 19, "section": "2.3",
     "text": "Every host must be prepared to accept datagrams of up to 576 octets…",
     "rank": 1, "scores": {"dense": 0.62, "keyword": 0.31, "rerank": 0.87}}
  ]
}
```

### `POST /api/v1/ask`
```json
{
  "question": "How large a datagram must every host accept?",
  "conversation_id": "optional-id",
  "document_ids": null,
  "retrieval_config": "hybrid_rerank",
  "top_k": 6,
  "persist": true
}
```

```json
{
  "conversation_id": "…", "message_id": "…",
  "answer": "Every host must be prepared to accept datagrams of up to 576 octets in length. [E1]",
  "insufficient_evidence": false,
  "provider": "extractive",
  "latency_ms": 412.7,
  "rewritten_query": null,
  "notes": ["answer composed extractively from cited passages",
            "question-term presence in evidence: 78%; best sentence coverage: 0.71"],
  "citations": [
    {"key": "E1", "chunk_id": "…", "document_id": "rfc0791-internet-protocol",
     "filename": "rfc791.txt", "page_start": 19, "page_end": 19, "section": "…",
     "excerpt": "Every host must be prepared to accept datagrams of up to 576 octets …",
     "scores": {"rerank": 0.91}}
  ],
  "evidence": [ {"key": "E1", "header": "[E1] rfc791.txt p19", "text": "…", "…": "…"} ],
  "retrieval": { "config": "hybrid_rerank", "candidate_count": 40, "…": "…" }
}
```

**No-answer**: `insufficient_evidence: true`, `answer` starts with
`INSUFFICIENT EVIDENCE: …` (with the measured reason), `citations: []`.

**Citation validation**: model-emitted `[E#]` keys not present in the evidence list
are stripped and reported in `notes` — fabricated references cannot survive.

---

## Conversations

| Method & path | Purpose |
|---|---|
| `POST /api/v1/conversations` `{title?, document_ids?}` | create |
| `GET /api/v1/conversations` | list (owner-scoped, newest first, includes `message_count`) |
| `GET /api/v1/conversations/{id}/messages` | ordered messages with citations/retrieval JSON |
| `DELETE /api/v1/conversations/{id}` | delete conversation + messages |

Cross-owner access returns **404** (no existence leak).

---

## Analysis

| Method & path | Body | Returns |
|---|---|---|
| `POST /api/v1/analysis/summarize` | `{document_id, max_sentences?}` | `{method, sentences:[{text, score, page_start, page_end, section, filename}], summary, notes}` |
| `POST /api/v1/analysis/compare` | `{document_a, document_b}` | `{document_a/b: stats, shared_topics:[{similarity, topic_excerpt_a/b, a_ref, b_ref}], key_points_a/b, potential_conflicts:[{reason, confidence, a_excerpt, b_excerpt, a_ref, b_ref, detection}]}` |
| `POST /api/v1/analysis/entities` | `{document_id}` | `{extracted: {dates:[{value, iso, excerpt, page…}], years, acronyms, units, name_candidates}, inferred: {date_range}, notes}` |

`shared_topics` and `potential_conflicts` are explicitly labelled **inferred/heuristic**
in their fields (`detection: "heuristic - candidate conflict, verify manually"`).

---

## Evaluation

| Method & path | Purpose |
|---|---|
| `POST /api/v1/evaluation/runs` `{name?, config_names?}` | execute the labelled dataset (synchronous; can take minutes) → run summary |
| `GET /api/v1/evaluation/runs` | list runs (status, dataset size, timestamps) |
| `GET /api/v1/evaluation/runs/{id}/report` | `{markdown, run}` rendered report |
| `GET /api/v1/evaluation/runs/{id}/results?config_name=` | per-question rows (metrics + answers) |

All metrics are computed during the run — nothing is read from pre-recorded files.

---

## Quick cURL tour

```bash
curl -s localhost:8000/api/v1/health | jq

curl -s -X POST localhost:8000/api/v1/documents/upload \
  -F "file=@data/corpus/files/rfc4180.txt" | jq

curl -s -X POST localhost:8000/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"escaping double quotes in csv","retrieval_config":"hybrid_rerank"}' | jq '.chunks[0]'

curl -s -X POST localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"How is a double quote escaped inside a CSV field?"}' | jq '{answer, citations}'

curl -s -X POST localhost:8000/api/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"chocolate croissant recipe"}' | jq '{answer, insufficient_evidence}'
```
