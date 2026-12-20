"""Tests for the evaluation pipeline and metrics (executed, not mocked scores)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragdoc.evaluation.dataset import Anchor, EvalQuestion
from ragdoc.evaluation.metrics import compute_answer_metrics, compute_retrieval_metrics
from ragdoc.generation.answering import AnswerResult, GroundedAnswerer
from ragdoc.generation.llm import MockLLMProvider
from ragdoc.retrieval.types import RetrievalResult, RetrievedChunk


def _chunk(i: int, text: str, document_id: str = "doc1", page: int | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{i}",
        document_id=document_id,
        filename=f"{document_id}.txt",
        title=None,
        text=text,
        chunk_index=i,
        page_start=page,
        page_end=page,
        section=None,
        scores={"dense": 0.5},
        rank=i,
    )


def _question(**overrides) -> EvalQuestion:
    base = dict(
        id="q1",
        question="What is the unique evidence phrase?",
        type="factoid",
        answerable=True,
        reference_answer="The unique evidence phrase is stated.",
        expected_document_ids=["doc1"],
        expected_anchors=[
            Anchor(document_id="doc1", text="unique evidence phrase", page=None)
        ],
    )
    base.update(overrides)
    return EvalQuestion(**base)


def _retrieval(chunks: list[RetrievedChunk]) -> RetrievalResult:
    return RetrievalResult(query="q", config_name="hybrid", chunks=chunks,
                           candidate_count=len(chunks))


class TestPrecisionRecall:
    def test_perfect_anchor_coverage(self):
        q = _question()
        retrieved = [
            _chunk(1, "the unique evidence phrase appears here", "doc1"),
            _chunk(2, "unrelated content about weather", "doc2"),
            _chunk(3, "more unrelated content", "doc3"),
        ]
        m = compute_retrieval_metrics(q, retrieved)
        assert m.precision_at_k == pytest.approx(1 / 3)
        assert m.recall_at_k == 1.0
        assert m.hit_at_k == 1.0
        assert m.doc_recall_at_k == 1.0
        assert m.anchors_covered == 1

    def test_no_overlap_scores_zero(self):
        q = _question()
        retrieved = [_chunk(1, "nothing relevant at all", "doc2")]
        m = compute_retrieval_metrics(q, retrieved)
        assert m.precision_at_k == 0.0
        assert m.recall_at_k == 0.0
        assert m.hit_at_k == 0.0
        assert m.doc_recall_at_k == 0.0

    def test_empty_retrieval(self):
        m = compute_retrieval_metrics(_question(), [])
        assert m.precision_at_k == 0.0
        assert m.recall_at_k == 0.0
        assert m.hit_at_k == 0.0

    def test_document_only_labels(self):
        q = _question(expected_anchors=[], expected_document_ids=["docA", "docB"])
        retrieved = [_chunk(1, "any text", "docA")]
        m = compute_retrieval_metrics(q, retrieved)
        assert m.recall_at_k == 0.0  # no anchors -> recall via docs handled below
        assert m.doc_recall_at_k == pytest.approx(0.5)


class TestAnswerMetrics:
    def test_extractive_answer_handles_wrapped_lines(self):
        question = (
            "According to RFC 4180, how should CSV fields containing commas be enclosed?"
        )
        chunks = [
            _chunk(
                1,
                "6. Fields containing line breaks (CRLF), double quotes, and commas\n"
                "should be enclosed in double-quotes. For example:"
            )
        ]

        answer = GroundedAnswerer().answer_from_retrieval(
            question=question,
            retrieval=_retrieval(chunks),
        )

        assert answer.insufficient is False
        assert "should be enclosed in double-quotes" in answer.answer_text

    def test_extractive_answer_is_faithful(self, embedder):
        q = _question(
            question="What does the unique evidence phrase say?",
            expected_document_ids=["doc1"],
            expected_anchors=[Anchor(document_id="doc1", text="unique evidence phrase")],
        )
        chunks = [_chunk(1, "The unique evidence phrase says the valve stays open during testing.")]
        answer = GroundedAnswerer().answer_from_retrieval(
            question=q.question, retrieval=_retrieval(chunks)
        )
        m = compute_answer_metrics(q, answer, embedder=embedder)
        assert answer.insufficient is False
        assert m.faithfulness == pytest.approx(1.0)
        assert m.citation_correctness == 1.0
        assert m.citation_coverage == 1.0
        assert m.abstention_correct is True

    def test_ungrounded_llm_claim_scores_low(self, embedder):
        q = _question()
        chunks = [_chunk(1, "The unique evidence phrase says the valve stays open during testing.")]
        mock = MockLLMProvider(responses=["Penguins migrate south every winter. [E1]"])
        answer = GroundedAnswerer(provider=mock).answer_from_retrieval(
            question=q.question, retrieval=_retrieval(chunks)
        )
        m = compute_answer_metrics(q, answer, embedder=embedder)
        assert m.faithfulness < 0.5

    def test_abstention_scores_faithful_and_correct(self, embedder):
        q_unanswerable = _question(
            answerable=False,
            expected_document_ids=[],
            expected_anchors=[],
            reference_answer="",
        )
        answer = GroundedAnswerer().answer_from_retrieval(
            question="anything", retrieval=_retrieval([])
        )
        m = compute_answer_metrics(q_unanswerable, answer, embedder=embedder)
        assert m.abstained is True
        assert m.abstention_correct is True
        assert m.faithfulness == 1.0

    def test_missing_abstention_is_incorrect(self, embedder):
        q_unanswerable = _question(
            answerable=False, expected_document_ids=[], expected_anchors=[], reference_answer=""
        )
        answer = AnswerResult(
            question="q",
            answer_text="Some confident sounding answer about valves and testing. [E1]",
            citations=[],
            evidence=[],
            insufficient=False,
            provider="extractive",
            retrieval=_retrieval([]),
            latency_ms=1.0,
        )
        m = compute_answer_metrics(q_unanswerable, answer, embedder=embedder)
        assert m.abstention_correct is False

    def test_fabricated_citation_reduces_correctness(self, embedder):
        # citation points at a document that does not carry the anchor
        q = _question()
        answer = AnswerResult(
            question=q.question,
            answer_text="The unique evidence phrase is mentioned somewhere in the corpus. [E1]",
            citations=[],
            evidence=[],
            insufficient=False,
            provider="extractive",
            retrieval=_retrieval([_chunk(1, "totally different text", "doc9")]),
            latency_ms=1.0,
        )
        # build a citation object manually pointing at the wrong doc
        from ragdoc.generation.answering import Citation

        answer.citations = [
            Citation(
                key="E1", chunk_id="c1", document_id="doc9", filename="doc9.txt",
                title=None, page_start=None, page_end=None, section=None,
                excerpt="totally different text",
            )
        ]
        m = compute_answer_metrics(q, answer, embedder=embedder)
        assert m.citation_correctness == 0.0

    def test_answer_relevance_orders_better_answer_higher(self, embedder):
        q = _question(question="What does the unique evidence phrase say?")
        evidence = "The unique evidence phrase says the valve stays open during testing."
        good = AnswerResult(
            question=q.question,
            answer_text="The unique evidence phrase says the valve stays open during testing. [E1]",
            citations=[], evidence=[], insufficient=False, provider="extractive",
            retrieval=_retrieval([]), latency_ms=1.0,
        )
        bad = AnswerResult(
            question=q.question,
            answer_text="Banana bread requires ripe bananas, flour and a loaf pan. [E1]",
            citations=[], evidence=[], insufficient=False, provider="extractive",
            retrieval=_retrieval([]), latency_ms=1.0,
        )
        mg = compute_answer_metrics(q, good, embedder=embedder)
        mb = compute_answer_metrics(q, bad, embedder=embedder)
        assert mg.answer_relevance > mb.answer_relevance
        assert evidence  # keep the local var used for clarity


class TestRunEvaluationExecuted:
    """Run the full evaluation on a tiny dataset + two configs (real execution)."""

    @pytest.fixture()
    def tiny_dataset(self, tmp_path):
        path = tmp_path / "tiny.jsonl"
        rows = [
            {
                "id": "t1",
                "question": "What is the escape sequence for a double quote in CSV?",
                "type": "factoid",
                "answerable": True,
                "expected_document_ids": ["rfc4180-csv"],
                "expected_anchors": [],
                "reference_answer": "A double quote is escaped by writing two double quotes.",
                "notes": "",
            },
            {
                "id": "t2",
                "question": "Who won the 1974 world cup final according to the cookbook?",
                "type": "factoid",
                "answerable": False,
                "expected_document_ids": [],
                "expected_anchors": [],
                "reference_answer": "",
                "notes": "unanswerable on purpose",
            },
        ]
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return path

    def test_run_evaluation_produces_measured_metrics(
        self, test_env, tiny_dataset, embedder, reranker, index_doc
    ):
        from ragdoc.config import get_settings
        from ragdoc.evaluation.runner import DEFAULT_CONFIGS, run_evaluation

        settings = get_settings()
        index_doc(
            "rfc4180.txt",
            (Path(__file__).resolve().parents[1] / "data/corpus/files/rfc4180.txt").read_bytes(),
            owner="test-owner",
            document_id="rfc4180-csv",
        )

        specs = [s for s in DEFAULT_CONFIGS if s.name in ("fixed_dense", "recursive_hybrid")]
        outcome = run_evaluation(
            owner_id="test-owner",
            specs=specs,
            settings=settings,
            dataset_path=tiny_dataset,
            persist=True,
        )
        assert outcome["dataset_size"] == 2
        assert len(outcome["results"]) == 2
        for res in outcome["results"]:
            summary = res["summary"]
            assert summary["abstention_accuracy"] in (0.0, 0.5, 1.0)
            metrics = summary["metrics"]
            assert 0.0 <= metrics["faithfulness"] <= 1.0
            assert 0.0 <= metrics["citation_correctness"] <= 1.0
            assert summary["latency_ms"]["p50"] >= 0
            assert len(res["per_question"]) == 2
            t2 = next(r for r in res["per_question"] if r["question_id"] == "t2")
            assert t2["answerable"] is False
            assert t2["insufficient"] is True
            assert t2["answer_metrics"]["abstention_correct"] is True

        from sqlalchemy import select

        from ragdoc.db.models import EvalRun
        from ragdoc.db.session import get_session_factory

        session = get_session_factory()()
        try:
            runs = session.execute(select(EvalRun)).scalars().all()
            assert len(runs) == 1
            assert runs[0].status == "completed"
        finally:
            session.close()
