# Database & storage schema

PostgreSQL via SQLAlchemy 2 + Alembic. Migration: `alembic/versions/d744f9767946_initial_schema.py`.
Runtime vector storage is a separate ChromaDB directory (see below).

## Entity-relationship overview

```
documents 1───* chunks                conversations 1───* messages
   │              │                          │
   │              │ (document_id, owner_id)   │ (conversation_id)
   ▼              ▼                          ▼
            [ChromaDB collection]        eval_runs 1───* eval_results
            ids = chunks.id               (payload JSON per question)
```

## `documents`

| column | type | notes |
|---|---|---|
| `id` | varchar(32) PK | `new_id()` (128-bit hex) — stable across re-index; corpus ingest passes the manifest id |
| `owner_id` | varchar(128) | tenant isolation key (unique with sha256) |
| `filename` | varchar(512) | original upload name |
| `doc_type` | varchar(16) | `pdf \| docx \| txt \| csv` |
| `content_type` | varchar(128) | from extension map |
| `byte_size` | bigint | |
| `sha256` | char(64) | **unique per owner** → de-duplication |
| `title` | varchar(1024) nullable | PDF metadata / DOCX title style |
| `source_url` | text nullable | provenance for corpus files |
| `page_count` | int nullable | `None` for plain txt/csv without form-feeds |
| `language` | varchar(32) nullable | reserved |
| `metadata` | jsonb | `validation_warnings`, extraction stats (`row_count`, `columns`, `docx_author`, …) |
| `status` | varchar(16) | `uploaded → processing → indexed \| failed` |
| `error_message` | text nullable | committed failure text (retry-safe) |
| `chunk_count` | int | last successful index size |
| `created_at` / `updated_at` | timestamptz | |

Indexes: PK `id`, `uq_documents_sha_owner (sha256, owner_id)`, `ix_documents_owner_status (owner_id, status)`.

## `chunks`

| column | type | notes |
|---|---|---|
| `id` | varchar(32) PK | deterministic: `sha1(document_id + ":" + chunk_index)` |
| `document_id` | varchar(32) FK → documents.id ON DELETE CASCADE | |
| `owner_id` | varchar(128) | denormalised for fast owner scoping |
| `chunk_index` | int | order inside the document |
| `text` | text | chunk content (single source of truth for retrieval) |
| `page_start` / `page_end` | int nullable | page range (PDF pages, TXT form-feeds, CSV = None) |
| `section` | varchar(1024) nullable | nearest heading (structure-aware chunking) |
| `char_start` / `char_end` | int | offsets into the flattened document text |
| `token_count` | int | |
| `metadata` | jsonb | `strategy`, `chunk_size`, `overlap` used for this chunk |
| `tsv` | tsvector **generated** (`to_tsvector('english', text)`, stored) | never written by app code |

Indexes: `ix_chunks_tsv` **GIN** (full-text), `(document_id, chunk_index)`,
`(owner_id, document_id)`.
The generated column is created by Alembic (autogenerate does *not* infer computed
columns — verified via `information_schema.columns.is_generated = 'ALWAYS'`).

## `conversations`

`id` (varchar32 PK), `owner_id`, `title`, `document_ids` (jsonb list — optional scope),
`created_at`, `updated_at` (touched on new messages). Index `(owner_id, updated_at)`.

## `messages`

`id` (PK), `conversation_id` FK → conversations ON DELETE CASCADE, `role`
(`user | assistant`), `content` (text), `citations` (jsonb list),
`retrieval` (jsonb summary: config, candidate counts, timings), `created_at`.
Ordered by `created_at ASC` for history rendering; history endpoints trim to the
N most recent turns.

## `eval_runs`

`id` (PK), `name`, `status` (`running | completed | failed`), `config` (jsonb: full
config specs + provider), `dataset_path`, `dataset_size`, `summary` (jsonb: per-config
summaries), `error_message`, `started_at`, `finished_at`, `created_at`.

## `eval_results`

`id` (PK), `run_id` FK → eval_runs ON DELETE CASCADE, `question_id`, `config_name`,
`payload` (jsonb: answer, citations, per-question retrieval + answer metrics,
latency). One row per (run, question, config).

## ChromaDB (vector store)

- Directory: `CHROMA_DIR` (default `data/chroma/`, git-ignored), single collection
  `ragdoc_chunks`.
- Entry: `id = chunks.id`, embedding = 384-dim float32 (L2-normalised, cosine
  space), `metadatas = {document_id, owner_id}` (chunk text is **not** duplicated
  into Chroma — it is read back from Postgres).
- Writes: `upsert_and_prune` first upserts the new id set, then deletes stale ids
  belonging to the same document (re-index safe). `delete_document` removes all ids
  of a document (owner-checked).
- Reads: `query(vector, top_k, owner_id, document_ids)` — metadata filters keep
  tenant isolation at the ANN level.

## Consistency rules

1. Registration commits first (document row exists even if indexing fails).
2. Indexing: chunk rows → `flush` → embed → Chroma `upsert_and_prune` → commit.
   Any exception rolls back the transaction, then a fresh committed `FAILED`
   document marker is written with the error text.
3. Deletion: vectors first, then rows, then file, then commit (FK cascade cleans
   messages/eval rows).
4. Evaluation re-index uses one transaction per document (commit per document) so a
   crash leaves a consistent, resumable state.
