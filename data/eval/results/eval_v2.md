# Evaluation report: eval_v2

* Dataset: `/home/user/RAG-document/data/eval/dataset/rag_eval_v1.jsonl` (36 questions)
* Provider: `extractive`
* Generated: 2026-12-17T20:09:33+0000

All numbers below were produced by executing the pipeline on the labelled dataset; retrieval metrics are computed against document/anchor labels, faithfulness is measured by grounding answer sentences in the cited evidence text, and latencies are wall-clock measurements.

| Config | Chunking | Retrieval | P@k | R@k (anchors) | Hit@k | Doc recall | Faithfulness | Ans. relevance | Query coverage | Citation corr. | Abstention acc. | Latency p50 (ms) | Latency p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed_dense | fixed | dense | 0.153 | 0.681 | 0.611 | 0.949 | 0.782 | 0.443 | 0.323 | 0.977 | 0.778 | 21.380 | 28.014 |
| recursive_hybrid | recursive | hybrid | 0.135 | 0.694 | 0.611 | 0.944 | 0.757 | 0.460 | 0.341 | 0.972 | 0.722 | 39.421 | 59.462 |
| recursive_hybrid_rerank | recursive | hybrid_rerank | 0.254 | 0.806 | 0.750 | 0.958 | 0.833 | 0.512 | 0.409 | 0.958 | 0.861 | 1656.326 | 2988.197 |
| structure_hybrid_rerank | structure | hybrid_rerank | 0.210 | 0.778 | 0.694 | 0.972 | 0.861 | 0.491 | 0.403 | 0.972 | 0.833 | 1773.619 | 2825.548 |

## Retrieval recall by question type

| Config | aggregate | comparison | date | definition | factoid | multi_doc | no_answer | number | reasoning |
|---|---|---|---|---|---|---|---|---|---|
| fixed_dense | 0.500 | 0.000 | 0.000 | 1.000 | 0.615 | 0.250 | 1.000 | 1.000 | 0.750 |
| recursive_hybrid | 0.500 | 0.000 | 0.000 | 1.000 | 0.692 | 0.500 | 1.000 | 0.833 | 0.750 |
| recursive_hybrid_rerank | 0.500 | 0.500 | 0.500 | 1.000 | 0.769 | 0.750 | 1.000 | 0.833 | 1.000 |
| structure_hybrid_rerank | 0.500 | 0.000 | 0.500 | 1.000 | 0.615 | 1.000 | 1.000 | 1.000 | 1.000 |

_Metric definitions: see `docs/EVALUATION.md`. LLM-as-judge scores are not included; deterministic metrics only._