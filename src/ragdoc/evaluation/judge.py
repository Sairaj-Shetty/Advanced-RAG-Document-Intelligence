"""Optional LLM-as-judge helpers.

.. important::
   The committed evaluation results (``data/eval/results/``) were produced by
   the **deterministic metrics** in :mod:`ragdoc.evaluation.metrics` with the
   offline extractive answer engine - *not* by an LLM judge. This module is an
   optional hook for users who configure an OpenAI-compatible endpoint and want
   an additional qualitative signal.

   Known limitations of LLM judges in general (and of this implementation in
   particular):

   * judgments are stochastic unless temperature=0 and even then can vary
     across model versions;
   * judges can be biased toward longer answers and toward their own
     model family's style;
   * they cannot verify facts that are absent from the provided evidence;
   * cost and latency scale with dataset size.

   Any judge-based score must be reported separately from the deterministic
   metrics and tagged with model name, prompt version and date.
"""

from __future__ import annotations

import json
import re

from ragdoc.generation.llm import LLMProvider

JUDGE_PROMPT = (
    "You are grading a RAG system. Grade 0-4 for each axis. "
    "Answer ONLY with a JSON object {\"faithfulness\": n, \"relevance\": n}.\n"
    "Question: {question}\nEvidence: {evidence}\nAnswer: {answer}"
)


def judge_answer(provider: LLMProvider, question: str, evidence: str, answer: str) -> dict:
    raw = provider.complete(
        "You are a strict evaluator of retrieval-augmented answers.",
        JUDGE_PROMPT.format(question=question, evidence=evidence[:4000], answer=answer),
        max_tokens=200,
    )
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"error": "judge returned non-JSON output", "raw": raw[:500]}
    try:
        data = json.loads(match.group(0))
        return {
            "faithfulness": float(data.get("faithfulness", 0)),
            "relevance": float(data.get("relevance", 0)),
        }
    except (json.JSONDecodeError, TypeError, ValueError):
        return {"error": "judge returned invalid JSON", "raw": raw[:500]}
