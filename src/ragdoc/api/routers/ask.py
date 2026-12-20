"""Question answering endpoint (grounded answers + citations)."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_answerer, get_db, get_owner
from ragdoc.api.schemas import AskRequest, AskResponse, EvidenceOut, CitationOut, RetrievalInfo
from ragdoc.config import Settings, get_settings
from ragdoc.conversation.manager import ConversationManager, NotFoundError
from ragdoc.generation.answering import GroundedAnswerer
from ragdoc.generation.llm import get_provider
from ragdoc.generation.rewriting import rewrite_query
from ragdoc.retrieval.pipeline import RetrievalConfig

router = APIRouter(prefix="/ask", tags=["ask"], dependencies=[Depends(check_api_key)])


@router.post("", response_model=AskResponse)
def ask(
    body: AskRequest,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
    answerer: GroundedAnswerer = Depends(get_answerer),
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    history: list[dict] = []
    conversation_id = body.conversation_id
    if conversation_id:
        try:
            history = ConversationManager.history(
                db, owner_id, conversation_id, max_turns=settings.max_history_turns
            )
        except NotFoundError as exc:
            raise NotFoundError(str(exc)) from exc

    search_query, rewrite_strategy = rewrite_query(body.question, history, provider=get_provider())
    rewritten = search_query if rewrite_strategy else None

    rcfg = RetrievalConfig.from_settings(settings, body.retrieval_config)
    if body.top_k is not None:
        rcfg.top_k = body.top_k

    answer = answerer.answer(
        question=body.question,
        owner_id=owner_id,
        document_ids=body.document_ids,
        retrieval_config=rcfg,
        rewritten_query=rewritten,
    )

    if conversation_id and body.persist:
        ConversationManager.add_message(
            db,
            owner_id,
            conversation_id,
            role="user",
            content=body.question,
            retrieval={"rewritten_query": rewritten},
        )
        ConversationManager.add_message(
            db,
            owner_id,
            conversation_id,
            role="assistant",
            content=answer.answer_text,
            citations=[c.to_dict() for c in answer.citations],
            retrieval={
                "config": answer.retrieval.config_name,
                "chunk_ids": [c.chunk_id for c in answer.retrieval.chunks],
                "notes": answer.notes,
                "provider": answer.provider,
                "insufficient": answer.insufficient,
            },
        )
        db.commit()

    return AskResponse(
        question=answer.question,
        answer=answer.answer_text,
        insufficient_evidence=answer.insufficient,
        provider=answer.provider,
        latency_ms=round(answer.latency_ms, 2),
        rewritten_query=answer.rewritten_query,
        notes=answer.notes,
        citations=[CitationOut(**c.to_dict()) for c in answer.citations],
        evidence=[
            EvidenceOut(
                key=b.key,
                header=b.header,
                text=b.chunk.text,
                chunk_id=b.chunk.chunk_id,
                document_id=b.chunk.document_id,
                filename=b.chunk.filename,
                page_start=b.chunk.page_start,
                page_end=b.chunk.page_end,
                section=b.chunk.section,
            )
            for b in answer.evidence
        ],
        retrieval=RetrievalInfo(
            query=answer.retrieval.query,
            config=answer.retrieval.config_name,
            candidate_count=answer.retrieval.candidate_count,
            dense_hits=answer.retrieval.dense_hits,
            keyword_hits=answer.retrieval.keyword_hits,
            reranked=answer.retrieval.reranked,
            timings_ms={k: round(v * 1000, 2) for k, v in answer.retrieval.timings.items()},
            notes=answer.retrieval.notes,
        ),
        conversation_id=conversation_id,
    )
