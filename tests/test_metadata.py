"""Tests for the ingestion pipeline: statuses, dedup, metadata, deletion."""

from __future__ import annotations

import pytest

from ragdoc.ingestion.pipeline import process_document, register_upload
from ragdoc.ingestion.validators import ValidationError
from tests.conftest import make_txt


class TestRegister:
    def test_registers_document_row(self, db, settings, clean_vector_store):
        data = make_txt("Title", "body text")
        result = register_upload(db, "test-owner", "note.txt", data, settings=settings)
        assert result.duplicate is False
        doc = result.document
        assert doc.status == "uploaded"
        assert doc.doc_type == "txt"
        assert doc.sha256
        assert len(doc.sha256) == 64
        assert doc.byte_size == len(data)
        assert doc.title is None  # title is extracted during processing
        assert "validation_warnings" in doc.metadata_

    def test_sha256_dedup(self, db, settings, clean_vector_store):
        data = make_txt("T", "same content")
        first = register_upload(db, "test-owner", "a.txt", data, settings=settings)
        db.commit()
        second = register_upload(db, "test-owner", "b.txt", data, settings=settings)
        assert second.duplicate is True
        assert second.document.id == first.document.id

    def test_same_bytes_different_owner_not_duplicate(self, db, settings, clean_vector_store):
        data = make_txt("T", "shared content")
        register_upload(db, "owner-a", "a.txt", data, settings=settings)
        db.commit()
        other = register_upload(db, "owner-b", "a.txt", data, settings=settings)
        assert other.duplicate is False
        assert other.document.owner_id == "owner-b"

    def test_rejects_invalid_extension(self, db, settings, clean_vector_store):
        with pytest.raises(ValidationError):
            register_upload(db, "test-owner", "x.exe", b"MZ...", settings=settings)


class TestProcessing:
    def test_successful_processing(self, db, settings, clean_vector_store, index_doc):
        doc_id, outcome = index_doc(
            "ok.txt",
            make_txt("Report", "First paragraph about monitoring.\n\nSecond paragraph about results."),
        )
        from sqlalchemy import select

        from ragdoc.db.models import Chunk, Document

        doc = db.execute(select(Document).where(Document.id == doc_id)).scalar_one()
        assert doc.status == "indexed"
        assert outcome.status == "indexed"
        assert outcome.chunk_count > 0
        assert doc.chunk_count == outcome.chunk_count
        assert doc.updated_at is not None

        chunks = db.execute(select(Chunk).where(Chunk.document_id == doc_id)).scalars().all()
        assert len(chunks) == outcome.chunk_count
        assert all(c.text for c in chunks)
        assert all(c.chunk_index is not None for c in chunks)
        assert all(c.token_count > 0 for c in chunks)

    def test_page_metadata_from_txt_form_feeds(self, db, settings, clean_vector_store, index_doc):
        data = (
            ("page one content " * 90).encode()
            + b"\x0c"
            + ("page two content " * 90).encode()
            + b"\x0c"
            + ("third page content " * 90).encode()
        )
        doc_id, outcome = index_doc("paged.txt", data)
        from sqlalchemy import select

        from ragdoc.db.models import Chunk, Document

        doc = db.execute(select(Document).where(Document.id == doc_id)).scalar_one()
        assert doc.page_count == 3
        chunks = db.execute(
            select(Chunk).where(Chunk.document_id == doc_id).order_by(Chunk.chunk_index)
        ).scalars().all()
        pages = sorted({c.page_start for c in chunks})
        assert pages == [1, 2, 3]

    def test_failure_marks_failed_with_error(self, db, settings, clean_vector_store):
        result = register_upload(db, "test-owner", "bad.pdf", b"%PDF- not really", settings=settings)
        db.commit()
        # extension+magic passed validation but extraction fails
        outcome = process_document(db, result.document.id, settings=settings, raise_errors=False)
        from sqlalchemy import select

        from ragdoc.db.models import Document

        doc = db.execute(select(Document).where(Document.id == result.document.id)).scalar_one()
        assert doc.status == "failed"
        assert outcome.status == "failed"
        assert doc.error_message

    def test_failure_allows_retry(self, db, settings, clean_vector_store, index_doc):
        doc_id, _ = index_doc("good.txt", make_txt("R", "recoverable content"))
        # simulate failure then reprocess
        from ragdoc.db.models import Document

        doc = db.get(Document, doc_id)
        doc.status = "failed"
        doc.error_message = "boom"
        db.commit()
        outcome = process_document(db, doc_id, settings=settings, raise_errors=True)
        db.commit()
        assert outcome.status == "indexed"
        assert doc.status == "indexed"
        assert doc.error_message is None

    def test_chunk_strategy_recorded(self, db, settings, clean_vector_store, index_doc):
        doc_id, _ = index_doc("s.txt", make_txt("S", "structure content " * 50), strategy="structure")
        from sqlalchemy import select

        from ragdoc.db.models import Chunk

        chunk = db.execute(
            select(Chunk).where(Chunk.document_id == doc_id).limit(1)
        ).scalar_one()
        assert chunk.metadata_["strategy"] == "structure"


class TestDeletion:
    def test_delete_removes_everything(self, db, settings, clean_vector_store, index_doc):
        doc_id, outcome = index_doc("del.txt", make_txt("D", "delete me " * 40))
        assert outcome.chunk_count > 0
        assert clean_vector_store.count() == outcome.chunk_count

        from ragdoc.ingestion.pipeline import delete_document

        removed = delete_document(db, doc_id, owner_id="test-owner")
        assert removed in (True, 1)

        from sqlalchemy import select

        from ragdoc.db.models import Chunk, Document

        assert db.get(Document, doc_id) is None
        left = db.execute(select(Chunk).where(Chunk.document_id == doc_id)).scalars().all()
        assert left == []
        assert clean_vector_store.count() == 0
