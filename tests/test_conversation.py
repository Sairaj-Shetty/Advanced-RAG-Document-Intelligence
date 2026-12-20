"""Tests for conversation manager, isolation and history trimming."""

from __future__ import annotations

import pytest

from ragdoc.conversation.manager import ConversationManager, NotFoundError


class TestLifecycle:
    def test_create_and_get(self, db):
        conv = ConversationManager.create(db, "test-owner", title="Hello", document_ids=["d1"])
        got = ConversationManager.get(db, "test-owner", conv.id)
        assert got.title == "Hello"
        assert got.document_ids == ["d1"]

    def test_list_scoped_to_owner(self, db):
        ConversationManager.create(db, "alice", title="A1")
        ConversationManager.create(db, "alice", title="A2")
        ConversationManager.create(db, "bob", title="B1")
        alice = ConversationManager.list(db, "alice")
        bob = ConversationManager.list(db, "bob")
        assert len(alice) == 2
        assert len(bob) == 1
        assert all(c.owner_id == "alice" for c in alice)

    def test_cross_owner_access_denied(self, db):
        conv = ConversationManager.create(db, "alice", title="secret")
        with pytest.raises(NotFoundError):
            ConversationManager.get(db, "bob", conv.id)

    def test_delete_conversation(self, db):
        conv = ConversationManager.create(db, "alice", title="gone")
        ConversationManager.delete(db, "alice", conv.id)
        with pytest.raises(NotFoundError):
            ConversationManager.get(db, "alice", conv.id)

    def test_delete_removes_messages(self, db):
        conv = ConversationManager.create(db, "alice")
        ConversationManager.add_message(db, "alice", conv.id, "user", "hi")
        ConversationManager.delete(db, "alice", conv.id)
        with pytest.raises(NotFoundError):
            ConversationManager.messages(db, "alice", conv.id)


class TestMessages:
    def test_messages_stored_in_order(self, db):
        conv = ConversationManager.create(db, "alice")
        ConversationManager.add_message(db, "alice", conv.id, "user", "first question")
        ConversationManager.add_message(
            db, "alice", conv.id, "assistant", "first answer",
            citations=[{"key": "E1"}], retrieval={"config": "hybrid"},
        )
        ConversationManager.add_message(db, "alice", conv.id, "user", "second question")
        msgs = ConversationManager.messages(db, "alice", conv.id)
        assert [m.role for m in msgs] == ["user", "assistant", "user"]
        assert msgs[0].content == "first question"
        assert msgs[2].content == "second question"

    def test_history_limit_trims_oldest(self, db):
        conv = ConversationManager.create(db, "alice")
        for i in range(10):
            ConversationManager.add_message(db, "alice", conv.id, "user", f"msg {i}")
        history = ConversationManager.history(db, "alice", conv.id, max_turns=4)
        assert len(history) == 4
        assert history[-1]["content"] == "msg 9"
        assert history[0]["content"] == "msg 6"

    def test_citations_serialised_as_json(self, db):
        conv = ConversationManager.create(db, "alice")
        ConversationManager.add_message(
            db, "alice", conv.id, "assistant", "answer",
            citations=[{"key": "E1", "document_id": "d", "filename": "f"}],
            retrieval={"config": "dense"},
        )
        msgs = ConversationManager.messages(db, "alice", conv.id)
        assert msgs[-1].citations[0]["key"] == "E1"
        assert msgs[-1].retrieval["config"] == "dense"

    def test_isolation_of_history(self, db):
        conv = ConversationManager.create(db, "alice")
        ConversationManager.add_message(db, "alice", conv.id, "user", "private stuff")
        with pytest.raises(NotFoundError):
            ConversationManager.history(db, "bob", conv.id)
