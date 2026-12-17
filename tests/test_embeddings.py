"""Tests for the ONNX embedding backend (real model, no mocks)."""

from __future__ import annotations

import numpy as np
import pytest


def test_shape_and_normalisation(embedder):
    vectors = embedder.embed(["hello world", "second sentence here"])
    assert vectors.shape == (2, 384)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_deterministic(embedder):
    a = embedder.embed_one("the quick brown fox jumps over the lazy dog")
    b = embedder.embed_one("the quick brown fox jumps over the lazy dog")
    assert np.allclose(a, b, atol=1e-5)


def test_similar_texts_closer_than_unrelated(embedder):
    query = "what is the minimum datagram size"
    similar = "hosts must accept datagrams up to 576 octets"
    unrelated = "the quarterly sales report showed record profits in tokyo"
    vq = embedder.embed_one(query)
    vs = embedder.embed_one(similar)
    vu = embedder.embed_one(unrelated)
    assert float(vq @ vs) > float(vq @ vu)


def test_empty_input(embedder):
    out = embedder.embed([])
    assert out.shape == (0, 384)


def test_batch_matches_singles(embedder):
    texts = ["alpha bravo charlie", "delta echo foxtrot", "golf hotel india"]
    batch = embedder.embed(texts)
    for i, t in enumerate(texts):
        assert np.allclose(batch[i], embedder.embed_one(t), atol=1e-4)


def test_not_random_vectors(embedder):
    """Sanity: embeddings of different inputs must actually differ."""
    a = embedder.embed_one("network protocols and routing")
    b = embedder.embed_one("gardening roses and tulips")
    assert not np.allclose(a, b)
