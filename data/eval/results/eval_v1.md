# Evaluation report: eval_v1

* Dataset: `/home/user/RAG-document/data/eval/dataset/rag_eval_v1.jsonl` (36 questions)
* Provider: `extractive`
* Generated: 2026-12-17T19:28:56+0000

All numbers below were produced by executing the pipeline on the labelled dataset; retrieval metrics are computed against document/anchor labels, faithfulness is measured by grounding answer sentences in the cited evidence text, and latencies are wall-clock measurements.

| Config | Chunking | Retrieval | P@k | R@k (anchors) | Hit@k | Doc recall | Faithfulness | Ans. relevance | Query coverage | Citation corr. | Abstention acc. | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_dense | fixed | dense | 0.152 | 0.708 | 0.639 | 0.977 | 0.838 | 0.309 | 0.214 | 1.000 | 0.472 | 25.070 | 28.082 |
| recursive_hybrid | recursive | hybrid | 0.125 | 0.681 | 0.611 | 0.972 | 0.880 | 0.284 | 0.203 | 1.000 | 0.417 | 35.991 | 54.523 |
| recursive_hybrid_rerank | recursive | hybrid_rerank | 0.197 | 0.722 | 0.639 | 0.917 | 0.889 | 0.282 | 0.200 | 1.000 | 0.417 | 1777.957 | 2844.734 |
| structure_hybrid_rerank | structure | hybrid_rerank | 0.197 | 0.722 | 0.639 | 0.917 | 0.889 | 0.282 | 0.200 | 1.000 | 0.417 | 1799.184 | 2795.515 |

## Retrieval recall by question type

| Config | aggregate | comparison | date | definition | factoid | multi_doc | no_answer | number | reasoning |
|---|---|---|---|---|---|---|---|---|---|
| fixed_dense | 0.500 | 0.000 | 0.000 | 1.000 | 0.692 | 0.750 | 1.000 | 0.833 | 0.750 |
| recursive_hybrid | 0.500 | 0.000 | 0.000 | 1.000 | 0.615 | 0.750 | 1.000 | 0.833 | 0.750 |
| recursive_hybrid_rerank | 0.000 | 0.000 | 0.500 | 1.000 | 0.615 | 1.000 | 1.000 | 0.833 | 1.000 |
| structure_hybrid_rerank | 0.000 | 0.000 | 0.500 | 1.000 | 0.615 | 1.000 | 1.000 | 0.833 | 1.000 |

_Metric definitions: see `docs/EVALUATION.md`. LLM-as-judge scores are not included; deterministic metrics only._