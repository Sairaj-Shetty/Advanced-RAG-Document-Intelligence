"""Tests for ChromaDB persistence: upsert, filtering, deletion, pruning."""

from __future__ import annotations

import numpy as np


def test_upsert_and_query(clean_vector_store, embedder):
    store = clean_vector_store
    texts = ["the cat sat on the mat", "quantum physics lecture notes", "baking sourdough bread"]
    emb = embedder.embed(texts)
    store.upsert(
        ids=["a", "b", "c"],
        embeddings=emb,
        metadatas=[
            {"document_id": "doc1", "owner_id": "o1"},
            {"document_id": "doc1", "owner_id": "o1"},
            {"document_id": "doc2", "owner_id": "o1"},
        ],
    )
    assert store.count() == 3
    hits = store.query(embedder.embed_one("feline on rug"), top_k=2, owner_id="o1")
    assert hits[0].chunk_id == "a"
    assert hits[0].similarity > 0.3


def test_owner_isolation(clean_vector_store, embedder):
    store = clean_vector_store
    emb = embedder.embed(["shared topic text about databases"])
    store.upsert(
        ids=["mine"],
        embeddings=emb,
        metadatas=[{"document_id": "d1", "owner_id": "alice"}],
    )
    assert store.query(embedder.embed_one("databases"), owner_id="bob") == []
    assert len(store.query(embedder.embed_one("databases"), owner_id="alice")) == 1


def test_document_filter(clean_vector_store, embedder):
    store = clean_vector_store
    emb = embedder.embed(["alpha text", "beta text"])
    store.upsert(
        ids=["1", "2"],
        embeddings=emb,
        metadatas=[
            {"document_id": "docA", "owner_id": "o"},
            {"document_id": "docB", "owner_id": "o"},
        ],
    )
    hits = store.query(embedder.embed_one("alpha beta"), owner_id="o", document_ids=["docB"])
    assert [h.chunk_id for h in hits] == ["2"]


def test_delete_document(clean_vector_store, embedder):
    store = clean_vector_store
    emb = embedder.embed(["one", "two"])
    store.upsert(
        ids=["1", "2"],
        embeddings=emb,
        metadatas=[
            {"document_id": "docA", "owner_id": "o"},
            {"document_id": "docB", "owner_id": "o"},
        ],
    )
    removed = store.delete_document("docA", owner_id="o")
    assert removed == 1
    assert store.count() == 1
    remaining = store.query(embedder.embed_one("one"), owner_id="o", document_ids=["docA"])
    assert remaining == []


def test_upsert_and_prune_removes_stale(clean_vector_store, embedder):
    store = clean_vector_store
    emb = embedder.embed(["v1 chunk one", "v1 chunk two", "v1 chunk three"])
    store.upsert(
        ids=["c1", "c2", "c3"],
        embeddings=emb,
        metadatas=[{"document_id": "d", "owner_id": "o"}] * 3,
    )
    # re-index produces fewer chunks
    emb2 = embedder.embed(["v2 chunk one", "v2 chunk two"])
    stale = store.upsert_and_prune(
        ids=["c1", "c2"],
        embeddings=emb2,
        metadatas=[{"document_id": "d", "owner_id": "o"}] * 2,
        document_id="d",
    )
    assert stale == 1
    assert store.count() == 2


def test_empty_query_returns_empty(clean_vector_store):
    assert clean_vector_store.query(np.zeros(384, dtype=np.float32), owner_id="x") == []
