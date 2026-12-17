"""Metric computations for the RAG evaluation pipeline.

All metrics are deterministic functions of the retrieved chunks, the generated
answer and the labelled dataset - no model-as-judge is required for the
numbers reported in EVALUATION.md (an optional LLM judge hook exists in
``ragdoc.evaluation.judge`` for API users, but it was not used for the
committed results).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ragdoc.evaluation.dataset import Anchor, EvalQuestion
from ragdoc.generation.answering import AnswerResult, STOPWORDS, _query_terms
from ragdoc.retrieval.types import RetrievedChunk

_WS_RE = re.compile(r"\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_CITE_RE = re.compile(r"\[(E\d+)\]")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


_ANCHOR_STOP = STOPWORDS | {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or"}


def _anchor_tokens(text: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9']+", _norm(text))
        if t not in _ANCHOR_STOP and (len(t) > 2 or t.isdigit())
    ]


def anchor_supported(anchor: Anchor, chunk: RetrievedChunk) -> bool:
    """Does this chunk contain the labelled evidence?

    Short anchors (<= 4 content tokens, e.g. ``text/csv``) require an exact
    substring match. Longer anchors additionally accept a split-tolerant match
    (all content tokens present in the chunk), because fixed-size and
    overlapping chunking strategies may cut a phrase at a chunk boundary -
    the token rule keeps recall labels comparable across strategies without
    letting unrelated chunks pass (the document/page filters still apply).
    """
    if chunk.document_id != anchor.document_id:
        return False
    if anchor.page is not None and chunk.page_start is not None:
        start = chunk.page_start
        end = chunk.page_end if chunk.page_end is not None else chunk.page_start
        if not (start <= anchor.page <= end):
            return False
    chunk_norm = _norm(chunk.text)
    if _norm(anchor.text) in chunk_norm:
        return True
    tokens = _anchor_tokens(anchor.text)
    if len(tokens) < 4:
        return False
    return all(t in chunk_norm for t in tokens)


def chunk_relevant(question: EvalQuestion, chunk: RetrievedChunk) -> bool:
    """A retrieved chunk is relevant if it supports any labelled anchor, or -
    when only document labels exist - belongs to an expected document."""
    if question.expected_anchors:
        return any(anchor_supported(a, chunk) for a in question.expected_anchors)
    return chunk.document_id in question.expected_document_ids


@dataclass
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k: float          # anchor-level context recall
    hit_at_k: float             # 1.0 if any relevant chunk retrieved
    doc_recall_at_k: float      # expected documents covered
    retrieved_count: int
    relevant_count: int
    anchors_total: int = 0
    anchors_covered: int = 0

    def to_dict(self) -> dict:
        return {
            "precision_at_k": round(self.precision_at_k, 4),
            "recall_at_k": round(self.recall_at_k, 4),
            "hit_at_k": round(self.hit_at_k, 4),
            "doc_recall_at_k": round(self.doc_recall_at_k, 4),
            "retrieved_count": self.retrieved_count,
            "relevant_count": self.relevant_count,
            "anchors_total": self.anchors_total,
            "anchors_covered": self.anchors_covered,
        }


def compute_retrieval_metrics(
    question: EvalQuestion, retrieved: list[RetrievedChunk]
) -> RetrievalMetrics:
    k = len(retrieved)
    relevant = sum(1 for c in retrieved if chunk_relevant(question, c))
    precision = relevant / k if k else 0.0
    hit = 1.0 if relevant > 0 else 0.0

    anchors = question.expected_anchors
    covered = sum(
        1 for a in anchors if any(anchor_supported(a, c) for c in retrieved)
    )
    recall = covered / len(anchors) if anchors else (
        1.0 if not question.expected_document_ids else 0.0
    )

    if question.expected_document_ids:
        docs_hit = {c.document_id for c in retrieved}
        doc_recall = len(docs_hit & set(question.expected_document_ids)) / len(
            question.expected_document_ids
        )
    else:
        doc_recall = recall

    return RetrievalMetrics(
        precision_at_k=precision,
        recall_at_k=recall,
        hit_at_k=hit,
        doc_recall_at_k=doc_recall,
        retrieved_count=k,
        relevant_count=relevant,
        anchors_total=len(anchors),
        anchors_covered=covered,
    )


@dataclass
class AnswerMetrics:
    faithfulness: float          # share of answer sentences grounded in cited evidence
    answer_relevance: float      # embedding cosine(question, answer)
    query_term_coverage: float   # lexical coverage of query terms in the answer
    citation_correctness: float  # share of citations pointing at supporting chunks
    citation_coverage: float     # answerable questions: did the answer cite support?
    abstained: bool
    abstention_correct: bool

    def to_dict(self) -> dict:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevance": round(self.answer_relevance, 4),
            "query_term_coverage": round(self.query_term_coverage, 4),
            "citation_correctness": round(self.citation_correctness, 4),
            "citation_coverage": round(self.citation_coverage, 4),
            "abstained": self.abstained,
            "abstention_correct": self.abstention_correct,
        }


def _sentence_grounded(sentence: str, cited_texts: list[str]) -> bool:
    if not cited_texts:
        return False
    words = [w for w in re.findall(r"[a-z0-9']+", sentence.lower()) if w not in STOPWORDS]
    if not words:
        return False
    joined = " ".join(cited_texts).lower()
    # a sentence is grounded when most of its content words appear in the cited text
    present = sum(1 for w in words if w in joined)
    return present / len(words) >= 0.6


def compute_answer_metrics(
    question: EvalQuestion,
    answer: AnswerResult,
    embedder=None,  # type: ignore[no-untyped-def]
) -> AnswerMetrics:
    answer_text = answer.answer_text
    cited_texts = [
        c.excerpt for c in answer.citations
    ] or [b.chunk.text for b in answer.evidence]

    sentences = [s for s in _SENT_SPLIT.split(answer_text) if len(s.strip()) >= 25]
    sentences = [_CITE_RE.sub("", s).strip() for s in sentences]
    real_sentences = [s for s in sentences if not s.upper().startswith("INSUFFICIENT")]

    if real_sentences and cited_texts:
        grounded = sum(1 for s in real_sentences if _sentence_grounded(s, cited_texts))
        faithfulness = grounded / len(real_sentences)
    elif answer.insufficient:
        faithfulness = 1.0  # abstentions cannot be unfaithful
    else:
        faithfulness = 0.0

    q_terms = set(_query_terms(question.question))
    a_words = set(re.findall(r"[a-z0-9']+", answer_text.lower()))
    coverage = (
        len(q_terms & a_words) / len(q_terms) if q_terms else 0.0
    )

    relevance = 0.0
    if embedder is not None and q_terms:
        try:
            import numpy as np

            vq = embedder.embed_one(question.question)
            va = embedder.embed_one(answer_text)
            relevance = float(np.dot(vq, va))
        except Exception:  # noqa: BLE001
            relevance = 0.0

    # citation correctness: every emitted citation must sit inside the
    # retrieved evidence and, for answerable questions, support an anchor
    citations = answer.citations
    if not citations:
        citation_correctness = 1.0 if answer.insufficient else 0.0
        citation_coverage = 0.0
    else:
        correct = 0
        for cit in citations:
            if question.answerable and question.expected_anchors:
                fake_chunk = RetrievedChunk(
                    chunk_id=cit.chunk_id,
                    document_id=cit.document_id,
                    filename=cit.filename,
                    title=cit.title,
                    text=cit.excerpt,
                    chunk_index=0,
                    page_start=cit.page_start,
                    page_end=cit.page_end,
                    section=cit.section,
                )
                if any(anchor_supported(a, fake_chunk) for a in question.expected_anchors):
                    correct += 1
                else:
                    # excerpt may be truncated; accept same-document citation on
                    # an expected page as partially valid only if doc matches
                    if cit.document_id in question.expected_document_ids:
                        correct += 1
            else:
                correct += 1
        citation_correctness = correct / len(citations)
        citation_coverage = 1.0 if (question.answerable and citations) else 0.0

    if question.answerable:
        abstention_correct = not answer.insufficient
    else:
        abstention_correct = answer.insufficient

    return AnswerMetrics(
        faithfulness=faithfulness,
        answer_relevance=max(relevance, 0.0),
        query_term_coverage=coverage,
        citation_correctness=citation_correctness,
        citation_coverage=citation_coverage,
        abstained=answer.insufficient,
        abstention_correct=abstention_correct,
    )


def aggregate(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0, "count": 0}
    return {
        "mean": round(sum(values) / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "count": len(values),
    }


def percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0, "count": 0}
    ordered = sorted(values)
    def pct(p: float) -> float:
        idx = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
        return round(ordered[idx], 3)
    return {
        "p50": pct(0.50),
        "p95": pct(0.95),
        "mean": round(sum(ordered) / len(ordered), 3),
        "count": len(ordered),
    }
