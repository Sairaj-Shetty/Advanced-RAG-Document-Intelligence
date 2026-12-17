"""Semantic / keyword / hybrid search endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_db, get_owner, get_pipeline
from ragdoc.api.schemas import SearchChunk, SearchRequest, SearchResponse
from ragdoc.retrieval.pipeline import RetrievalConfig, RetrievalPipeline

router = APIRouter(prefix="/search", tags=["search"], dependencies=[Depends(check_api_key)])


@router.post("", response_model=SearchResponse)
def search(
    body: SearchRequest,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    pipeline: RetrievalPipeline = Depends(get_pipeline),
) -> SearchResponse:
    config = RetrievalConfig.from_settings(pipeline.settings, body.retrieval_config)
    config.top_k = body.top_k
    result = pipeline.retrieve(
        query=body.query,
        owner_id=owner_id,
        document_ids=body.document_ids,
        config=config,
    )
    return SearchResponse(
        query=result.query,
        config=result.config_name,
        candidate_count=result.candidate_count,
        dense_hits=result.dense_hits,
        keyword_hits=result.keyword_hits,
        reranked=result.reranked,
        timings_ms={k: round(v * 1000, 2) for k, v in result.timings.items()},
        notes=result.notes,
        chunks=[SearchChunk(**c.to_dict()) for c in result.chunks],
    )
