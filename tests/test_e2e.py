"""End-to-end RAG tests over the real public corpus (registered documents).

These tests prove the full pipeline: register → chunk → embed → persist →
hybrid retrieve → rerank → grounded answer with citations that resolve to
real corpus chunks. LLM is the offline extractive engine (deterministic).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = REPO_ROOT / "data" / "corpus"





def _load(entry) -> bytes:
    return (CORPUS / "files" / entry["filename"]).read_bytes()


@pytest.fixture(scope="module")
def indexed_corpus(test_env):
    """Index two representative corpus documents once for the module."""
    from sqlalchemy import delete

    from ragdoc.config import get_settings
    from ragdoc.db.models import Chunk, Document
    from ragdoc.db.session import get_session_factory
    from ragdoc.ingestion.pipeline import process_document, register_upload
    from ragdoc.vectorstore import get_vector_store

    settings = get_settings()
    store = get_vector_store()
    store.reset()

    factory = get_session_factory()
    session = factory()
    session.execute(delete(Chunk))
    session.execute(delete(Document))
    session.commit()

    corpus_files = corpus_files_fixture()
    wanted = ["rfc4180-csv", "rfc8259-json"]
    ids: dict[str, str] = {}
    try:
        for key in wanted:
            entry = corpus_files[key]
            data = _load(entry)
            result = register_upload(
                session, "e2e-owner", entry["filename"], data,
                source_url=entry.get("canonical_url"), settings=settings,
                document_id=entry["id"],
            )
            session.commit()
            outcome = process_document(session, result.document.id, settings=settings, raise_errors=True)
            session.commit()
            ids[key] = result.document.id
        yield ids
    finally:
        session.execute(delete(Chunk))
        session.execute(delete(Document))
        session.commit()
        session.close()
        store.reset()


def corpus_files_fixture() -> dict:
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    entries = manifest["documents"] if isinstance(manifest, dict) else manifest
    return {entry["id"]: entry for entry in entries}


@pytest.mark.integration
class TestEndToEnd:
    def test_answer_with_real_citations(self, indexed_corpus, settings):
        from ragdoc.db.session import get_session_factory
        from ragdoc.generation.answering import GroundedAnswerer
        from ragdoc.retrieval.pipeline import retrieve

        session = get_session_factory()()
        try:
            res = retrieve(
                session=session,
                owner_id="e2e-owner",
                query="What size delimiters must fields containing commas use in CSV?",
                settings=settings,
                config_name="hybrid_rerank",
                top_k=6,
            )
            assert res.chunks, "expected retrieval hits from RFC 4180"
            answerer = GroundedAnswerer()
            result = answerer.answer_from_retrieval(
                question="What size delimiters must fields containing commas use in CSV?",
                retrieval=res,
            )
            assert result.insufficient is False
            assert result.citations
            rfc4180_id = indexed_corpus["rfc4180-csv"]
            assert any(c.document_id == rfc4180_id for c in result.citations)
            # every citation resolves to a real retrieved chunk
            hit_ids = {h.chunk_id for h in res.chunks}
            assert all(c.chunk_id in hit_ids for c in result.citations)
            # answer text must come from the cited evidence
            cited_text = " ".join(
                h.text for h in res.chunks if h.chunk_id in {c.chunk_id for c in result.citations}
            ).lower()
            answer_core = result.answer_text.split("[")[0].lower()
            tokens = [t for t in answer_core.split() if len(t) > 4][:6]
            assert any(t in cited_text for t in tokens), "answer content must come from cited evidence"
        finally:
            session.close()

    def test_unanswerable_question_abstains(self, indexed_corpus, settings):
        from ragdoc.db.session import get_session_factory
        from ragdoc.generation.answering import GroundedAnswerer
        from ragdoc.retrieval.pipeline import retrieve

        session = get_session_factory()()
        try:
            question = "What is the recipe for chocolate croissants?"
            res = retrieve(
                session=session,
                owner_id="e2e-owner",
                query=question,
                settings=settings,
                config_name="hybrid_rerank",
                top_k=6,
            )
            result = GroundedAnswerer().answer_from_retrieval(
                question=question, retrieval=res
            )
            assert result.insufficient is True
            assert result.citations == []
        finally:
            session.close()

    def test_document_filter_scope(self, indexed_corpus, settings):
        from ragdoc.db.session import get_session_factory
        from ragdoc.retrieval.pipeline import retrieve

        session = get_session_factory()()
        try:
            only_json = indexed_corpus["rfc8259-json"]
            res = retrieve(
                session=session,
                owner_id="e2e-owner",
                query="MUST strings be encoded using UTF-8",
                settings=settings,
                config_name="hybrid",
                top_k=5,
                document_ids=[only_json],
            )
            assert res.chunks
            assert {h.document_id for h in res.chunks} == {only_json}
        finally:
            session.close()
