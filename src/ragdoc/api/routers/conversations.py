"""Conversation history endpoints (owner-scoped)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ragdoc.api.deps import check_api_key, get_db, get_owner
from ragdoc.api.schemas import (
    ConversationCreate,
    ConversationOut,
    DeleteResponse,
    MessageListResponse,
    MessageOut,
)
from ragdoc.conversation.manager import ConversationManager, NotFoundError
from ragdoc.db.models import Message

router = APIRouter(
    prefix="/conversations", tags=["conversations"], dependencies=[Depends(check_api_key)]
)


def _conv_out(db: Session, conv) -> ConversationOut:  # type: ignore[no-untyped-def]
    count = int(
        db.execute(
            select(func.count())
            .select_from(Message)
            .where(Message.conversation_id == conv.id)
        ).scalar()
        or 0
    )
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        owner_id=conv.owner_id,
        document_ids=list(conv.document_ids or []),
        message_count=count,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.post("", response_model=ConversationOut, status_code=201)
def create_conversation(
    body: ConversationCreate,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> ConversationOut:
    conv = ConversationManager.create(
        db, owner_id=owner_id, title=body.title, document_ids=body.document_ids
    )
    db.commit()
    db.refresh(conv)
    return _conv_out(db, conv)


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> list[ConversationOut]:
    convs = ConversationManager.list(db, owner_id)
    return [_conv_out(db, c) for c in convs]


@router.get("/{conversation_id}", response_model=ConversationOut)
def get_conversation(
    conversation_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> ConversationOut:
    try:
        conv = ConversationManager.get(db, owner_id, conversation_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _conv_out(db, conv)


@router.get("/{conversation_id}/messages", response_model=MessageListResponse)
def get_messages(
    conversation_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> MessageListResponse:
    try:
        msgs = ConversationManager.messages(db, owner_id, conversation_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return MessageListResponse(
        conversation_id=conversation_id,
        items=[
            MessageOut(
                id=m.id,
                role=m.role,
                content=m.content,
                citations=list(m.citations or []),
                created_at=m.created_at,
            )
            for m in msgs
        ],
    )


@router.delete("/{conversation_id}", response_model=DeleteResponse)
def delete_conversation(
    conversation_id: str,
    owner_id: str = Depends(get_owner),
    db: Session = Depends(get_db),
) -> DeleteResponse:
    try:
        ConversationManager.delete(db, owner_id, conversation_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    db.commit()
    return DeleteResponse(deleted=True, document_id=conversation_id)
