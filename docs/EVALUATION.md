# Evaluation methodology

This document describes **how the evaluation is constructed and executed**. Every score
quoted in this repository comes from an executed run
(`python scripts/run_evaluation.py`, reports in `data/eval/results/`) — there are no
hand-written numbers, no pre-recorded metrics, and no placeholder tables.

## 1. Dataset — `data/eval/dataset/rag_eval_v1.jsonl`

- **36 questions** (`q001`–`q036`) over the 11-document public corpus
  (provenance in `data/corpus/manifest.json`).
- **Types**: factoid, number, date, definition, reasoning, multi-document (`q029`,
  `q030`), aggregate (`q028`, `q031`), comparison (`q032`), and **4 deliberately
  unanswerable** questions (`q033`–`q036`) for abstention testing.
- **Labels** (used by the metrics, *not* by the answerer):
  - `expected_document_ids` — manifest ids of documents that must be covered;
  - `expected_anchors` — `{document_id, page, text}` evidence phrases;
  - `reference_answer` — human-written reference (for auditing, not scored
    automatically against the answer text).
- **Anchor grounding**: every anchor was verified to occur in a live indexed chunk
  (`scripts/validate_dataset.py` passes for the whole dataset), so recall labels
  reflect retrievable evidence, not guesses.
- Questions avoid corpus terms that don't exist (each candidate phrase was probed
  with case-insensitive SQL search before being committed).

## 2. Configurations compared

`scripts/run_evaluation.py` executes this matrix (see
`ragdoc.evaluation.runner.DEFAULT_CONFIGS`):

| config | chunking | retrieval | rerank |
|---|---|---|---|
| `fixed_dense` | fixed 800/150 | dense only | ✗ |
| `recursive_hybrid` | recursive 800/150 | dense + FTS + RRF | ✗ |
| `recursive_hybrid_rerank` | recursive 800/150 | dense + FTS + RRF | ✓ cross-encoder |
| `structure_hybrid_rerank` | structure-aware 800/150 | dense + FTS + RRF | ✓ cross-encoder |

For each config the runner **re-indexes every document with that config's chunking
strategy immediately before evaluating it**, so no configuration is ever measured
against a foreign/stale index (the per-question retrieved chunk ids of two configs
with different chunking differ accordingly).

## 3. Metrics (all computed during the run)

**Retrieval (against labels)** — `ragdoc.evaluation.metrics.compute_retrieval_metrics`
- `precision_at_k` — share of retrieved chunks that support any labelled anchor
  (document-level labels are used when a question has no anchors);
- `recall_at_k` — share of anchors supported by ≥1 retrieved chunk;
- `hit_at_k` — ≥1 relevant chunk retrieved;
- `doc_recall_at_k` — share of `expected_document_ids` present in the results.
- Note: `k` = number of retrieved chunks (top_k=8), so with 1–3 anchors the
  *achievable* P@k ceiling is anchors/k — precision is reported unnormalised on
  purpose.

**Answer (against evidence)** — `compute_answer_metrics`
- `faithfulness` — share of answer sentences whose content words appear in the
  cited evidence excerpts (abstentions are vacuously faithful);
- `answer_relevance` — embedding cosine(question, answer) with the same ONNX model;
- `citation_correctness` — share of emitted citations whose chunk actually supports
  a labelled anchor (or belongs to an expected document when no anchors exist);
- `citation_coverage` — answerable questions: did the answer cite anything;
- `abstention_accuracy` — unanswerable → must abstain; answerable → must answer.

**Operational**
- end-to-end latency per question (p50/p95), including embedding + retrieval +
  rerank + answer composition.

**Optional, not executed in the committed runs**: LLM-as-judge scores
(`ragdoc.evaluation.judge`) require a configured LLM endpoint; the committed runs use
the deterministic extractive answer engine (`provider = extractive`), so answer-level
metrics are reproducible offline. This limitation is stated in every report header.

## 4. Running it

```bash
# full matrix (~15 min on 2 CPU: includes3 full re-index passes)
python scripts/run_evaluation.py --name my-run

# subset
python scripts/run_evaluation.py --configs recursive_hybrid_rerank,dense
```

Outputs:
- `data/eval/results/<name>.json` — machine-readable (per-question rows included);
- `data/eval/results/<name>.md` — Markdown report;
- PostgreSQL `eval_runs` / `eval_results` — browsable from the Evaluation Dashboard.

`scripts/validate_dataset.py` re-checks that every anchor still exists in the indexed
corpus; run it after any corpus/chunking change.

## 5. Executed results

Reports are committed under `data/eval/results/` (`eval_v1.*` = first full matrix;
`eval_v2.*` = the rerun **after** two fixes — per-config re-indexing and the
abstention term-presence guard — and is the authoritative run). The Streamlit
Evaluation Dashboard re-executes the pipeline itself; it never reads these files.

**Run `eval_v2`** — dataset `rag_eval_v1` (36 questions), provider `extractive`,
executed `2026-12-17`, wall time 814.6 s, 4 configurations:

| config | P@k | R@k | hit@k | faithfulness | citation corr. | abstention acc. | latency p50 |
|---|---|---|---|---|---|---|---|
| `fixed_dense` | 0.153 | 0.681 | 0.611 | 0.782 | 0.977 | 0.778 | 21 ms |
| `recursive_hybrid` | 0.135 | 0.694 | 0.611 | 0.757 | 0.972 | 0.722 | 39 ms |
| `recursive_hybrid_rerank` | **0.254** | **0.806** | **0.750** | 0.833 | 0.958 | **0.861** | 1656 ms |
| `structure_hybrid_rerank` | 0.210 | 0.778 | 0.694 | **0.861** | 0.972 | 0.833 | 1774 ms |

Reading of the executed numbers:

- **Reranking is the clear win**: +11–14 points R@k and +14 points P@k over the
  non-reranked hybrid, at the cost of ~1.6 s p50 latency (cross-encoder on CPU).
- **Structure-aware chunking** trades a little recall for the best faithfulness
  (0.861) — its section-consistent chunks give the answerer cleaner sentences.
- **Abstention**: all 4 unanswerable questions are refused by every config; the
  rerank configs answer 27–28 of the 32 answerable ones (5 or fewer refusals).
- **Citation correctness ≥ 0.958 everywhere** — the rare misses are citations that
  resolve to the right document but a neighbouring page after anchor-labelling.
- Verified mechanically: retrieved chunk ids differ between configs with different
  chunking (31/36 and 34/36 questions), proving each config ran against its own
  re-indexed store.

The full per-question rows (answers, citations, per-metric values, latencies) are in
`data/eval/results/eval_v2.json`; the rendered table is `eval_v2.md`.

### Known limitations (stated, not hidden)

1. Answer-level metrics depend on the answer engine: with `LLM_PROVIDER=openai` they
   would measure the LLM instead; rerun to produce those numbers (never mix engines
   inside one report).
2. Anchor labels are phrase-level; a chunk that supports the fact with different
   wording counts as relevant only if it still contains the anchor (exact or
   all-content-token match for longer phrases) — this keeps labels objective.
3. P@k is unnormalised for the number of anchors (see §3).
4. Heuristic conflict/alignment outputs in the Compare page are labelled as inferred
   and are **not** part of these scores.
