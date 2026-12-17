"""Document ingestion pipeline: validation -> extraction -> chunking ->
embedding -> vector index -> status bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ragdoc.chunking import ChunkingConfig, chunk_document
from ragdoc.config import Settings, get_settings
from ragdoc.db.models import Chunk, Document, DocumentStatus, new_id
from ragdoc.embeddings import get_embedder
from ragdoc.ingestion.extractors import extract_document
from ragdoc.ingestion.hashing import sha256_bytes
from ragdoc.ingestion.validators import ValidationError, validate_upload
from ragdoc.logging_conf import get_logger
from ragdoc.vectorstore import get_vector_store

logger = get_logger(__name__)


class ProcessingError(RuntimeError):
    pass


@dataclass
class UploadResult:
    document: Document
    duplicate: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class ProcessingOutcome:
    document_id: str
    status: str
    chunk_count: int = 0
    warnings: list[str] = field(default_factory=list)


def _upload_path(settings: Settings, document: Document) -> Path:
    directory = Path(settings.upload_dir)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{document.id}.{document.doc_type}"


def register_upload(
    session: Session,
    owner_id: str,
    filename: str,
    data: bytes,
    source_url: str | None = None,
    settings: Settings | None = None,
    document_id: str | None = None,
) -> UploadResult:
    """Validate, hash, de-duplicate and persist an uploaded file.

    ``document_id`` lets scripted ingestion (e.g. the evaluation corpus) use a
    stable, human-readable id instead of a random UUID; API uploads omit it.
    """
    settings = settings or get_settings()
    if document_id is not None and not (0 < len(document_id) <= 32):
        raise ValidationError("document_id must be 1-32 characters")
    result = validate_upload(filename, data, settings.max_upload_bytes)
    digest = sha256_bytes(data)

    existing = session.execute(
        select(Document).where(Document.owner_id == owner_id, Document.sha256 == digest)
    ).scalar_one_or_none()
    if existing is not None:
        return UploadResult(document=existing, duplicate=True)

    document = Document(
        id=document_id or new_id(),
        owner_id=owner_id,
        filename=Path(filename).name,
        doc_type=result.doc_type,
        content_type=result.content_type,
        byte_size=len(data),
        sha256=digest,
        source_url=source_url,
        status=DocumentStatus.UPLOADED.value,
        metadata_={"validation_warnings": result.warnings},
    )
    session.add(document)
    session.flush()
    _upload_path(settings, document).write_bytes(data)
    return UploadResult(document=document, duplicate=False, warnings=result.warnings)


def process_document(
    session: Session,
    document_id: str,
    settings: Settings | None = None,
    raise_errors: bool = True,
) -> ProcessingOutcome:
    """Run the full indexing pipeline for a document.

    On failure the document row is marked ``failed`` with the error message
    (unless ``raise_errors`` is False, used by background tasks that must not
    raise into the server).
    """
    settings = settings or get_settings()
    document = session.get(Document, document_id)
    if document is None:
        raise ProcessingError(f"document {document_id} not found")

    document.status = DocumentStatus.PROCESSING.value
    document.error_message = None
    session.flush()

    try:
        path = _upload_path(settings, document)
        if not path.exists():
            raise ProcessingError(f"uploaded file missing at {path}")
        data = path.read_bytes()

        # Defensive re-validation (files on disk could be stale/corrupted).
        validate_upload(document.filename, data, settings.max_upload_bytes)

        extracted = extract_document(document.doc_type, data)
        chunks = chunk_document(extracted, ChunkingConfig.from_settings(settings))
        if not chunks:
            raise ProcessingError("chunking produced no chunks")

        # --- replace previous index state (re-index support) ------------
        # Postgres is updated first; the vector store is updated after a
        # successful flush so a DB failure can never orphan live vectors.
        session.execute(delete(Chunk).where(Chunk.document_id == document.id))
        store = get_vector_store()

        owner = document.owner_id
        # Deterministic chunk ids (document + index) keep re-indexing and the
        # vector store ids reproducible across runs.
        rows = [
            Chunk(
                id=_chunk_id(document.id, c.chunk_index),
                document_id=document.id,
                owner_id=owner,
                chunk_index=c.chunk_index,
                text=c.text,
                page_start=c.page_start,
                page_end=c.page_end,
                section=c.section,
                char_start=c.char_start,
                char_end=c.char_end,
                token_count=c.token_count,
                metadata_={
                    "strategy": settings.chunking_strategy,
                    "chunk_size": settings.chunk_size,
                    "overlap": settings.chunk_overlap,
                },
            )
            for c in chunks
        ]
        session.add_all(rows)
        session.flush()

        embedder = get_embedder()
        embeddings = embedder.embed([c.text for c in chunks])
        metadatas = []
        for c, row in zip(chunks, rows):
            meta = {
                "document_id": document.id,
                "owner_id": owner,
                "doc_type": document.doc_type,
                "filename": document.filename,
                "chunk_index": c.chunk_index,
                "sha256": document.sha256,
            }
            if c.page_start is not None:
                meta["page_start"] = int(c.page_start)
            if c.page_end is not None:
                meta["page_end"] = int(c.page_end)
            if c.section:
                meta["section"] = str(c.section)[:500]
            metadatas.append(meta)
        store.upsert_and_prune(
            ids=[r.id for r in rows],
            embeddings=embeddings,
            metadatas=metadatas,
            document_id=document.id,
        )

        # --- update document --------------------------------------------
        document.chunk_count = len(rows)
        document.page_count = extracted.page_count
        if extracted.title and not document.title:
            document.title = extracted.title
        merged_meta = dict(document.metadata_ or {})
        merged_meta.update(extracted.metadata)
        merged_meta["extraction_warnings"] = extracted.warnings
        merged_meta["chunking"] = {
            "strategy": settings.chunking_strategy,
            "chunk_size": settings.chunk_size,
            "overlap": settings.chunk_overlap,
        }
        document.metadata_ = merged_meta
        document.status = DocumentStatus.INDEXED.value
        document.error_message = None
        session.flush()

        logger.info(
            "Indexed document %s (%s): %d chunks", document.id, document.filename, len(rows)
        )
        return ProcessingOutcome(
            document_id=document.id,
            status=document.status,
            chunk_count=len(rows),
            warnings=extracted.warnings,
        )

    except Exception as exc:  # noqa: BLE001 - record failure on the document row
        logger.exception("Indexing failed for document %s", document.id)
        failed_id = document.id
        # The work-in-progress transaction is poison; roll it back and record
        # the failure in a fresh transaction so the marker survives the
        # caller's own rollback.
        try:
            session.rollback()
        except Exception:  # noqa: BLE001
            pass
        try:
            fresh = session.get(Document, failed_id)
            if fresh is not None:
                fresh.status = DocumentStatus.FAILED.value
                fresh.error_message = str(exc)[:4000]
                session.commit()
        except Exception:  # noqa: BLE001
            logger.exception("Could not record failure for document %s", failed_id)
        if raise_errors:
            raise
        return ProcessingOutcome(document_id=failed_id, status=DocumentStatus.FAILED.value)


def delete_document(session: Session, document_id: str, owner_id: str, settings: Settings | None = None) -> bool:
    """Delete a document, its chunks, its vector entries and its stored file."""
    settings = settings or get_settings()
    document = session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if document is None:
        return False
    get_vector_store().delete_document(document.id, owner_id=owner_id)
    path = _upload_path(settings, document)
    if path.exists():
        path.unlink()
    session.delete(document)
    session.flush()
    logger.info("Deleted document %s (%s)", document.id, document.filename)
    return True


def _chunk_id(document_id: str, chunk_index: int | None = None) -> str:
    import hashlib

    if chunk_index is None:
        return hashlib.sha256(document_id.encode()).hexdigest()[:32]
    return hashlib.sha256(f"{document_id}:{chunk_index}".encode()).hexdigest()[:32]
