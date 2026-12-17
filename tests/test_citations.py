"""Tests for grounded answering, citation validation and abstention."""

from __future__ import annotations

from ragdoc.generation.answering import GroundedAnswerer, INSUFFICIENT_MARKER
from ragdoc.generation.llm import MockLLMProvider
from ragdoc.retrieval.types import RetrievalResult, RetrievedChunk


def _chunk(i: int, text: str, document_id: str = "doc1", page: int | None = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"c{i}",
        document_id=document_id,
        filename="doc.txt",
        title="Doc",
        text=text,
        chunk_index=i - 1,
        page_start=page,
        page_end=page,
        section=None,
        scores={"dense": 0.9 - i * 0.05, "rerank": 0.8},
        rank=i,
    )


def _retrieval(chunks: list[RetrievedChunk]) -> RetrievalResult:
    return RetrievalResult(
        query="q", config_name="hybrid", chunks=chunks, candidate_count=len(chunks)
    )


def _answerer(provider=None) -> GroundedAnswerer:
    return GroundedAnswerer(pipeline=None, provider=provider)


class TestExtractiveCitations:
    def test_citations_resolve_to_evidence(self):
        chunks = [
            _chunk(1, "Every host must accept datagrams up to 576 octets in length."),
            _chunk(2, "Unrelated evidence about routing metrics and timers."),
        ]
        result = _answerer().answer_from_retrieval(
            "How big must every datagram be that hosts accept?", _retrieval(chunks)
        )
        assert result.insufficient is False
        assert result.citations
        valid_ids = {c.chunk_id for c in chunks}
        for cit in result.citations:
            assert cit.chunk_id in valid_ids
            assert cit.excerpt
        assert "[E1]" in result.answer_text or "[E2]" in result.answer_text

    def test_no_evidence_abstains(self):
        result = _answerer().answer_from_retrieval("anything", _retrieval([]))
        assert result.insufficient is True
        assert INSUFFICIENT_MARKER in result.answer_text
        assert result.citations == []

    def test_low_presence_abstains(self):
        # evidence shares almost no content terms with the question
        chunks = [_chunk(1, "The committee met on Tuesday to discuss the annual agenda items.")]
        result = _answerer().answer_from_retrieval(
            "quantum entanglement in fibre optics", _retrieval(chunks)
        )
        assert result.insufficient is True
        assert result.citations == []

    def test_answer_come_from_supporting_evidence(self):
        chunks = [
            _chunk(1, "Port 53 is used by the domain name system for queries and responses."),
            _chunk(2, "The annual budget increased by four percent overall this year."),
        ]
        result = _answerer().answer_from_retrieval(
            "Which port does the domain name system use for queries?", _retrieval(chunks)
        )
        assert not result.insufficient
        cited_ids = {c.chunk_id for c in result.citations}
        supporting = {c.chunk_id for c in chunks if "port 53" in c.text.lower()}
        assert cited_ids & supporting


class TestLLMCitationValidation:
    def test_unknown_citation_keys_are_dropped(self):
        chunks = [_chunk(1, "Alpha evidence text that supports the claim about widgets.")]
        mock = MockLLMProvider(responses=["The widgets are alpha. [E1] and also [E9]."])
        result = _answerer(provider=mock).answer_from_retrieval(
            "What about widgets?", _retrieval(chunks)
        )
        assert result.insufficient is False
        assert [c.key for c in result.citations] == ["E1"]
        assert any("E9" in n for n in result.notes)
        assert "[E9]" not in result.answer_text
        assert len(mock.calls) == 1

    def test_model_insufficient_marker_abstains(self):
        chunks = [_chunk(1, "Alpha evidence text about widgets and gadgets.")]
        mock = MockLLMProvider(responses=["INSUFFICIENT EVIDENCE: nothing relevant."])
        result = _answerer(provider=mock).answer_from_retrieval(
            "unrelated?", _retrieval(chunks)
        )
        assert result.insufficient is True
        assert result.citations == []

    def test_provider_error_degrades_to_abstention(self):
        class Exploding:
            name = "boom"

            def complete(self, system, user, max_tokens=None):
                raise RuntimeError("connection refused")

        chunks = [_chunk(1, "Some evidence text about the topic at hand here.")]
        result = _answerer(provider=Exploding()).answer_from_retrieval(
            "what is the topic?", _retrieval(chunks)
        )
        assert result.insufficient is True
        assert "unavailable" in result.answer_text
