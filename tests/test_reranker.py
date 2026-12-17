"""Tests for the cross-encoder reranker."""

from __future__ import annotations

import pytest


def test_relevant_pair_scores_higher(reranker):
    query = "how many octets must every host accept for a datagram"
    relevant = "every host must be prepared to accept datagrams of up to 576 octets in length."
    irrelevant = "the annual shareholders meeting took place in the conference hall."
    scores = reranker.score(query, [relevant, irrelevant])
    assert scores[0] > scores[1]
    assert scores[0] > 0.10


def test_batch_consistency(reranker):
    query = "weather forecast for tomorrow"
    texts = ["rain expected in the evening", "completely unrelated sentence about taxes"]
    batch = reranker.score(query, texts)
    single = [reranker.score(query, [t])[0] for t in texts]
    assert pytest.approx(batch, rel=1e-4) == single


def test_empty_candidates(reranker):
    assert reranker.score("anything", []).size == 0


def test_flagged_candidates(reranker):
    query = "document formatting rules for csv files"
    texts = [
        "fields containing line breaks, double quotes or commas must be quoted.",
        "the giraffe slept under a baobab tree during the drought.",
    ]
    scores = reranker.score(query, texts)
    assert scores[0] > scores[1], "relevant passage must outscore unrelated text"
    assert float(scores[0]) > 0.0
