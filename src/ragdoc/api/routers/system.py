"""Health and settings endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ragdoc import __version__
from ragdoc.api.deps import check_api_key, get_db
from ragdoc.api.schemas import HealthOut
from ragdoc.config import Settings, get_settings
from ragdoc.db.models import Document, DocumentStatus
from ragdoc.embeddings import embedder_ready
from ragdoc.retrieval.reranker import reranker_ready
from ragdoc.vectorstore import get_vector_store

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthOut)
def health(db: Session = Depends(get_db), settings: Settings = Depends(get_settings)) -> HealthOut:
    from ragdoc.db.session import database_ready

    db_ok = database_ready()
    store_count = None
    store_error = None
    try:
        store_count = get_vector_store().count()
    except Exception as exc:  # noqa: BLE001
        store_error = str(exc)

    corpus_docs = None
    try:
        corpus_docs = int(
            db.execute(
                select(func.count())
                .select_from(Document)
                .where(Document.status == DocumentStatus.INDEXED.value)
            ).scalar()
            or 0
        )
    except Exception:  # noqa: BLE001
        corpus_docs = None

    status = "ok" if db_ok and store_error is None else "degraded"
    return HealthOut(
        status=status,
        version=__version__,
        database=db_ok,
        vector_store_count=store_count,
        embedding_model_ready=embedder_ready(settings),
        reranker_ready=reranker_ready(),
        llm_provider=settings.effective_llm_provider,
        corpus_documents=corpus_docs,
    )


@router.get("/settings", dependencies=[Depends(check_api_key)])
def effective_settings(settings: Settings = Depends(get_settings)) -> dict:
    return settings.public_dict()
