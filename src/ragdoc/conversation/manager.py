"""Conversation persistence with strict per-owner isolation.

Every read/write is filtered by ``owner_id``; a conversation belonging to a
different owner is reported as missing (never leaked).
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ragdoc.db.models import Conversation, Message


class NotFoundError(LookupError):
    pass


class ConversationManager:
    # -- conversations ---------------------------------------------------
    @staticmethod
    def create(
        session: Session,
        owner_id: str,
        title: str = "New conversation",
        document_ids: list[str] | None = None,
    ) -> Conversation:
        conv = Conversation(
            owner_id=owner_id,
            title=title[:512] or "New conversation",
            document_ids=document_ids or [],
        )
        session.add(conv)
        session.flush()
        return conv

    @staticmethod
    def list(session: Session, owner_id: str) -> list[Conversation]:
        stmt = (
            select(Conversation)
            .where(Conversation.owner_id == owner_id)
            .order_by(Conversation.updated_at.desc())
        )
        return list(session.execute(stmt).scalars().all())

    @staticmethod
    def get(session: Session, owner_id: str, conversation_id: str) -> Conversation:
        stmt = select(Conversation).where(
            Conversation.id == conversation_id, Conversation.owner_id == owner_id
        )
        conv = session.execute(stmt).scalar_one_or_none()
        if conv is None:
            raise NotFoundError(f"conversation {conversation_id} not found")
        return conv

    @staticmethod
    def delete(session: Session, owner_id: str, conversation_id: str) -> None:
        conv = ConversationManager.get(session, owner_id, conversation_id)
        session.execute(delete(Message).where(Message.conversation_id == conv.id))
        session.delete(conv)

    @staticmethod
    def touch(session: Session, conv: Conversation) -> None:
        from ragdoc.db.models import utcnow

        conv.updated_at = utcnow()

    # -- messages --------------------------------------------------------
    @staticmethod
    def add_message(
        session: Session,
        owner_id: str,
        conversation_id: str,
        role: str,
        content: str,
        citations: list | None = None,
        retrieval: dict | None = None,
    ) -> Message:
        ConversationManager.get(session, owner_id, conversation_id)  # ownership check
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations=citations or [],
            retrieval=retrieval or {},
        )
        session.add(msg)
        conv = session.get(Conversation, conversation_id)
        if conv is not None:
            ConversationManager.touch(session, conv)
        return msg

    @staticmethod
    def messages(session: Session, owner_id: str, conversation_id: str) -> list[Message]:
        ConversationManager.get(session, owner_id, conversation_id)
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
        )
        return list(session.execute(stmt).scalars().all())

    @staticmethod
    def history(
        session: Session, owner_id: str, conversation_id: str, max_turns: int = 8
    ) -> list[dict]:
        """Return up to ``max_turns`` most recent messages as role/content dicts."""
        msgs = ConversationManager.messages(session, owner_id, conversation_id)
        recent = msgs[-max_turns:] if max_turns > 0 else msgs
        return [{"role": m.role, "content": m.content} for m in recent]


@dataclass
class ConversationSummary:
    id: str
    title: str
    message_count: int
    document_ids: list
    created_at: str
    updated_at: str

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "message_count": self.message_count,
            "document_ids": self.document_ids,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
