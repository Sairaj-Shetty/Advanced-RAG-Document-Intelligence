"""Grounded answer generation with citation validation.

Two engines share the same evidence/citation contract:

* **extractive** - deterministic offline composition of the best-scoring
  sentences from the retrieved evidence. Every emitted sentence carries the
  key of the block it came from, so citations are correct by construction.
  Used when no LLM API key is configured (including all executed evaluations
  in this repository unless an API key is provided).
* **llm** - any OpenAI-compatible chat model prompted with the same evidence
  blocks. Model-emitted citation keys are validated against the actual
  evidence; unknown keys are discarded, and the answer can abstain.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

from ragdoc.config import get_settings
from ragdoc.generation import prompts
from ragdoc.generation.context import EvidenceBlock, build_evidence, evidence_map, render_evidence
from ragdoc.generation.llm import ExtractiveProvider, LLMProvider, get_provider
from ragdoc.logging_conf import get_logger
from ragdoc.retrieval.pipeline import RetrievalConfig, RetrievalPipeline, get_retrieval_pipeline
from ragdoc.retrieval.types import RetrievalResult

logger = get_logger(__name__)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
    "how", "i", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there",
    "these", "they", "this", "to", "was", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "you", "your", "do", "does", "did", "can", "could", "would",
    "should", "about", "into", "than", "then", "them", "we", "our", "us", "not", "no",
    "if", "he", "she", "his", "her", "had", "been", "being", "from", "also", "any", "each",
}

TERM_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
CITATION_RE = re.compile(r"\[(E\d+)\]")
INSUFFICIENT_MARKER = "INSUFFICIENT EVIDENCE"

MIN_COVERAGE_SUFFICIENT = 0.45
MIN_COVERAGE_PARTIAL = 0.30
MIN_TERM_PRESENCE = 0.50
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class Citation:
    key: str
    chunk_id: str
    document_id: str
    filename: str
    title: str | None
    page_start: int | None
    page_end: int | None
    section: str | None
    excerpt: str
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "key": self.key,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "title": self.title,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "excerpt": self.excerpt,
            "scores": self.scores,
        }


@dataclass
class AnswerResult:
    question: str
    answer_text: str
    citations: list[Citation]
    evidence: list[EvidenceBlock]
    insufficient: bool
    provider: str
    retrieval: RetrievalResult
    latency_ms: float
    notes: list[str] = field(default_factory=list)
    rewritten_query: str | None = None

    def to_dict(self, include_retrieval: bool = True) -> dict:
        data = {
            "question": self.question,
            "answer": self.answer_text,
            "insufficient_evidence": self.insufficient,
            "provider": self.provider,
            "latency_ms": round(self.latency_ms, 2),
            "rewritten_query": self.rewritten_query,
            "notes": self.notes,
            "citations": [c.to_dict() for c in self.citations],
            "evidence": [
                {
                    "key": b.key,
                    "header": b.header,
                    "text": b.chunk.text,
                    "chunk_id": b.chunk.chunk_id,
                    "document_id": b.chunk.document_id,
                    "filename": b.chunk.filename,
                    "page_start": b.chunk.page_start,
                    "page_end": b.chunk.page_end,
                    "section": b.chunk.section,
                }
                for b in self.evidence
            ],
        }
        if include_retrieval:
            data["retrieval"] = self.retrieval.to_dict()
        return data


def _query_terms(question: str) -> list[str]:
    terms = []
    for t in TERM_RE.findall(question.lower()):
        if t in STOPWORDS or len(t) < 2:
            continue
        terms.append(t)
    return terms


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for piece in SENTENCE_RE.split(text):
        s = " ".join(piece.split())
        if len(s) >= 25:
            out.append(s)
    return out


class GroundedAnswerer:
    def __init__(
        self,
        pipeline: RetrievalPipeline | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.settings = get_settings()
        self.pipeline = pipeline or get_retrieval_pipeline()
        self._provider_override = provider

    @property
    def provider(self) -> LLMProvider:
        return self._provider_override or get_provider()

    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        owner_id: str,
        document_ids: list[str] | None = None,
        retrieval_config: RetrievalConfig | None = None,
        rewritten_query: str | None = None,
    ) -> AnswerResult:
        query = rewritten_query or question
        retrieval = self.pipeline.retrieve(
            query=query,
            owner_id=owner_id,
            document_ids=document_ids,
            config=retrieval_config,
        )
        return self.answer_from_retrieval(
            question=question,
            retrieval=retrieval,
            rewritten_query=rewritten_query,
        )

    # ------------------------------------------------------------------
    def answer_from_retrieval(
        self,
        question: str,
        retrieval: RetrievalResult,
        rewritten_query: str | None = None,
    ) -> AnswerResult:
        started = time.perf_counter()
        notes: list[str] = []

        if retrieval.is_empty:
            return AnswerResult(
                question=question,
                answer_text=(
                    "INSUFFICIENT EVIDENCE: no passages in the selected documents matched "
                    "the question, so no grounded answer can be given."
                ),
                citations=[],
                evidence=[],
                insufficient=True,
                provider=self.provider.name,
                retrieval=retrieval,
                latency_ms=(time.perf_counter() - started) * 1000,
                notes=retrieval.notes + ["no evidence retrieved"],
                rewritten_query=rewritten_query,
            )

        blocks = build_evidence(retrieval.chunks, max_chars=self.settings.max_context_chars)

        if isinstance(self.provider, ExtractiveProvider) or self.provider.name == "extractive":
            result = self._extractive_answer(question, retrieval, blocks)
        else:
            result = self._llm_answer(question, retrieval, blocks)

        result.latency_ms = (time.perf_counter() - started) * 1000
        result.rewritten_query = rewritten_query
        result.notes = retrieval.notes + result.notes
        return result

    # ------------------------------------------------------------------
    def _extractive_answer(
        self, question: str, retrieval: RetrievalResult, blocks: list[EvidenceBlock]
    ) -> AnswerResult:
        terms = _query_terms(question)
        question_numbers = set(NUMBER_RE.findall(question))
        if not terms:
            return AnswerResult(
                question=question,
                answer_text=(
                    "INSUFFICIENT EVIDENCE: the question contains no searchable content "
                    "terms, so no grounded answer can be given."
                ),
                citations=[],
                evidence=blocks,
                insufficient=True,
                provider="extractive",
                retrieval=retrieval,
                latency_ms=0.0,
                notes=["empty query terms"],
            )

        # Inverse-document-frequency weights across the evidence set.
        # Terms that appear in NO evidence block are excluded from the
        # denominator (they can never be covered by any sentence) and instead
        # feed the term-presence guard below, which keeps genuinely
        # unanswerable questions in the abstention path.
        n_docs = len(blocks)
        df: dict[str, int] = {t: 0 for t in terms}
        for block in blocks:
            low = block.chunk.text.lower()
            for t in terms:
                if t in low:
                    df[t] += 1
        present = [t for t in terms if df[t] > 0]
        if not present:
            return self._insufficient(
                question, retrieval, blocks,
                "none of the question terms appear in the retrieved evidence",
            )
        presence_ratio = len(present) / len(terms)
        idf = {t: math.log((n_docs + 1) / (df[t] + 0.5)) + 1.0 for t in present}
        total_idf = sum(idf.values())

        candidates: list[tuple[float, str, EvidenceBlock, str]] = []
        for block in blocks:
            best: tuple[float, str] | None = None
            for sent in _sentences(block.chunk.text):
                low = sent.lower()
                cov = sum(idf[t] for t in terms if t in low) / total_idf
                if question_numbers and any(num in low for num in question_numbers):
                    cov += 0.20  # exact number match is strong evidence for factoids
                if best is None or cov > best[0]:
                    best = (cov, sent)
            if best is not None:
                candidates.append((best[0], best[1], block, block.key))

        if not candidates:
            return self._insufficient(question, retrieval, blocks, "no sentences in evidence")

        candidates.sort(key=lambda c: -c[0])
        best_cov = candidates[0][0]
        if presence_ratio < MIN_TERM_PRESENCE:
            return self._insufficient(
                question,
                retrieval,
                blocks,
                f"only {presence_ratio:.0%} of question terms occur in the "
                f"evidence (< {MIN_TERM_PRESENCE:.0%})",
            )
        if best_cov < MIN_COVERAGE_SUFFICIENT:
            return self._insufficient(
                question,
                retrieval,
                blocks,
                f"best evidence coverage {best_cov:.2f} < {MIN_COVERAGE_SUFFICIENT}",
            )

        selected: list[tuple[str, str, EvidenceBlock]] = []
        used_sents: set[str] = set()
        for cov, sent, block, key in candidates:
            if cov < MIN_COVERAGE_SUFFICIENT and selected:
                continue
            if sent in used_sents:
                continue
            selected.append((sent, key, block))
            used_sents.add(sent)
            if len(selected) >= self.settings.answer_max_sentences:
                break

        # Emit in retrieval order for readability.
        order = {b.key: i for i, b in enumerate(blocks)}
        selected.sort(key=lambda item: order.get(item[2].key, 999))

        parts = [f"{sent} [{key}]" for sent, key, _ in selected]
        answer_text = " ".join(parts)
        citations = self._citations_for_keys([k for _, k, _ in selected], blocks)

        notes: list[str] = ["answer composed extractively from cited passages"]
        notes.append(
            f"question-term presence in evidence: {presence_ratio:.0%}; "
            f"best sentence coverage: {best_cov:.2f}"
        )
        if best_cov < 0.65:
            notes.append("evidence partially covers the question; answer may be incomplete")
        if len({b.key for _, _, b in selected}) == 1 and len(blocks) > 1:
            notes.append("answer supported by a single evidence block")

        return AnswerResult(
            question=question,
            answer_text=answer_text,
            citations=citations,
            evidence=blocks,
            insufficient=False,
            provider="extractive",
            retrieval=retrieval,
            latency_ms=0.0,
            notes=notes,
        )

    # ------------------------------------------------------------------
    def _llm_answer(
        self, question: str, retrieval: RetrievalResult, blocks: list[EvidenceBlock]
    ) -> AnswerResult:
        user_prompt = prompts.USER_ANSWER.format(
            evidence=render_evidence(blocks), question=question
        )
        try:
            raw = self.provider.complete(prompts.SYSTEM_ANSWER, user_prompt)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully, never fabricate
            logger.warning("LLM call failed: %s", exc)
            return AnswerResult(
                question=question,
                answer_text=(
                    "INSUFFICIENT EVIDENCE: the language model backend is unavailable "
                    f"({type(exc).__name__}), so no grounded answer could be generated."
                ),
                citations=[],
                evidence=blocks,
                insufficient=True,
                provider=getattr(self.provider, "name", "unknown"),
                retrieval=retrieval,
                latency_ms=0.0,
                notes=[f"provider error: {exc}"],
            )

        text = (raw or "").strip()
        notes: list[str] = []
        insufficient = INSUFFICIENT_MARKER.upper() in text[:120].upper()

        keys_in_answer = CITATION_RE.findall(text)
        valid_keys = [k for k in dict.fromkeys(keys_in_answer) if k in {b.key for b in blocks}]
        invalid_keys = [k for k in dict.fromkeys(keys_in_answer) if k not in {b.key for b in blocks}]

        citations: list[Citation] = []
        if not insufficient:
            if invalid_keys:
                notes.append(f"dropped unknown citation keys: {', '.join(invalid_keys)}")
                for k in invalid_keys:
                    text = text.replace(f"[{k}]", "")
            if not valid_keys:
                notes.append(
                    "model answer contained no valid evidence citations; "
                    "treat it as ungrounded until verified against the evidence list"
                )
            citations = self._citations_for_keys(valid_keys, blocks, full_excerpt=True)

        return AnswerResult(
            question=question,
            answer_text=text,
            citations=citations,
            evidence=blocks,
            insufficient=insufficient,
            provider=getattr(self.provider, "name", "llm"),
            retrieval=retrieval,
            latency_ms=0.0,
            notes=notes,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _insufficient(
        question: str, retrieval: RetrievalResult, blocks: list[EvidenceBlock], reason: str
    ) -> AnswerResult:
        return AnswerResult(
            question=question,
            answer_text=(
                f"INSUFFICIENT EVIDENCE: retrieved passages do not reliably answer the "
                f"question ({reason})."
            ),
            citations=[],
            evidence=blocks,
            insufficient=True,
            provider="extractive",
            retrieval=retrieval,
            latency_ms=0.0,
            notes=["abstained: " + reason],
        )

    @staticmethod
    def _citations_for_keys(
        keys: list[str], blocks: list[EvidenceBlock], full_excerpt: bool = False
    ) -> list[Citation]:
        by_key = evidence_map(blocks)
        citations: list[Citation] = []
        for key in dict.fromkeys(keys):
            block = by_key.get(key)
            if block is None:
                continue
            c = block.chunk
            excerpt = c.text if full_excerpt else c.text[:300]
            citations.append(
                Citation(
                    key=key,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    filename=c.filename,
                    title=c.title,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    section=c.section,
                    excerpt=excerpt if len(excerpt) <= 400 else excerpt[:400] + " …",
                    scores=c.scores,
                )
            )
        return citations
