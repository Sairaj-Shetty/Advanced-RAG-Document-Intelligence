"""Document analysis endpoints: summarize, compare, entity extraction."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_db, get_owner
from ragdoc.api.schemas import CompareRequest, EntitiesRequest, SummarizeRequest
from ragdoc.analysis import compare_documents, extract_entities, summarize_document
from ragdoc.generation.llm import ExtractiveProvider, get_provider

router = APIRouter(prefix="/analysis", tags=["analysis"], dependencies=[Depends(check_api_key)])


@router.post("/summarize")
def summarize(
    body: SummarizeRequest,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> dict:
    provider = get_provider()
    if isinstance(provider, ExtractiveProvider):
        provider = None  # force the extractive summarizer
    return summarize_document(
        db,
        document_id=body.document_id,
        owner_id=owner_id,
        provider=provider,
        max_sentences=body.max_sentences,
    )


@router.post("/compare")
def compare(
    body: CompareRequest,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> dict:
    return compare_documents(
        db,
        document_a=body.document_a,
        document_b=body.document_b,
        owner_id=owner_id,
        max_points=body.max_points,
    )


@router.post("/entities")
def entities(
    body: EntitiesRequest,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> dict:
    return extract_entities(db, document_id=body.document_id, owner_id=owner_id)
