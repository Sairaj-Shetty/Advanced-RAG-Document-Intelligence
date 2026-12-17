"""Document upload / listing / indexing / deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_db, get_owner
from ragdoc.api.schemas import (
    ChunkListResponse,
    ChunkOut,
    DeleteResponse,
    DocumentListResponse,
    DocumentOut,
    IndexResponse,
    UploadResponse,
)
from ragdoc.config import Settings, get_settings
from ragdoc.db.models import Chunk, Document, DocumentStatus
from ragdoc.ingestion.pipeline import delete_document, process_document, register_upload

router = APIRouter(prefix="/documents", tags=["documents"], dependencies=[Depends(check_api_key)])


def _background_index(document_id: str) -> None:
    from ragdoc.db.session import session_scope

    try:
        with session_scope() as session:
            process_document(session, document_id, raise_errors=False)
    except Exception:  # noqa: BLE001 - background task; failure recorded on the row
        pass


@router.post("/upload", response_model=UploadResponse, status_code=202)
async def upload_document(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    source_url: str | None = Form(default=None),
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    data = await file.read()
    result = register_upload(
        session=db,
        owner_id=owner_id,
        filename=file.filename or "",
        data=data,
        source_url=source_url,
        settings=settings,
    )
    if result.duplicate:
        return UploadResponse(
            document=DocumentOut.model_validate(result.document),
            duplicate=True,
            queued_for_indexing=False,
            message="An identical file (same content hash) is already in your library.",
        )
    background.add_task(_background_index, result.document.id)
    return UploadResponse(
        document=DocumentOut.model_validate(result.document),
        duplicate=False,
        warnings=result.warnings,
        queued_for_indexing=True,
        message="Upload accepted; indexing started.",
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status: str | None = Query(default=None),
    q: str | None = Query(default=None, description="filename/title search"),
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    stmt = select(Document).where(Document.owner_id == owner_id)
    count_stmt = select(func.count()).select_from(Document).where(Document.owner_id == owner_id)
    if status:
        stmt = stmt.where(Document.status == status)
        count_stmt = count_stmt.where(Document.status == status)
    if q:
        pattern = f"%{q}%"
        stmt = stmt.where(Document.filename.ilike(pattern) | Document.title.ilike(pattern))
        count_stmt = count_stmt.where(
            Document.filename.ilike(pattern) | Document.title.ilike(pattern)
        )
    total = int(db.execute(count_stmt).scalar() or 0)
    stmt = stmt.order_by(Document.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    docs = list(db.execute(stmt).scalars().all())
    return DocumentListResponse(
        items=[DocumentOut.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(
    document_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> DocumentOut:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"document {document_id} not found")
    return DocumentOut.model_validate(doc)


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_chunks(
    document_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> ChunkListResponse:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"document {document_id} not found")
    total = int(
        db.execute(
            select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)
        ).scalar()
        or 0
    )
    rows = db.execute(
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).scalars().all()
    return ChunkListResponse(
        document_id=document_id,
        items=[ChunkOut.model_validate(r) for r in rows],
        total=total,
    )


@router.post("/{document_id}/index", response_model=IndexResponse)
def reindex_document(
    document_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> IndexResponse:
    doc = db.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"document {document_id} not found")
    outcome = process_document(session=db, document_id=document_id, settings=settings)
    return IndexResponse(
        document_id=outcome.document_id,
        status=outcome.status,
        chunk_count=outcome.chunk_count,
        warnings=outcome.warnings,
    )


@router.delete("/{document_id}", response_model=DeleteResponse)
def remove_document(
    document_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DeleteResponse:
    deleted = delete_document(db, document_id, owner_id, settings=settings)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"document {document_id} not found")
    return DeleteResponse(deleted=True, document_id=document_id)
