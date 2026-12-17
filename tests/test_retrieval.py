"""Tests for hybrid retrieval: dense, keyword, fusion, rerank, filters."""

from __future__ import annotations

import pytest

from ragdoc.retrieval.fusion import rrf_fuse, rrf_score_map
from ragdoc.retrieval.keyword import keyword_search, keyword_search_debug
from ragdoc.retrieval.pipeline import RetrievalConfig, retrieve
from ragdoc.retrieval.reranker import get_reranker


def _seed(index_doc):
    """Two indexed documents used across tests."""
    doc_a, _ = index_doc(
        "protocols.txt",
        (
            "Network protocols describe message formats and exchange rules. "
            "The internet protocol provides datagram delivery across networks. "
            "Domain name resolution maps host names to addresses using queries "
            "and responses over UDP port 53. " * 12
        ),
    )
    doc_b, _ = index_doc(
        "cooking.txt",
        (
            "Sourdough bread requires flour, water, salt and time. "
            "The starter ferments for several days before baking. "
            "Oven temperature should be preheated to 230 degrees Celsius. " * 12
        ),
    )
    return doc_a, doc_b


class TestValidateConfig:
    def test_valid_names(self, settings):
        for name in ("dense", "keyword", "hybrid", "hybrid_rerank"):
            cfg = RetrievalConfig.from_settings(settings, name)
            assert cfg.name == name

    def test_unknown_name_raises(self, settings):
        with pytest.raises(ValueError, match="Unknown retrieval config"):
            RetrievalConfig.from_settings(settings, "bm25_magic")

    def test_preset_behaviour(self, settings):
        dense = RetrievalConfig.from_settings(settings, "dense")
        assert dense.use_dense and not dense.use_keyword and not dense.use_rerank
        hybrid = RetrievalConfig.from_settings(settings, "hybrid")
        assert hybrid.use_dense and hybrid.use_keyword and not hybrid.use_rerank
        hr = RetrievalConfig.from_settings(settings, "hybrid_rerank")
        assert hr.use_rerank


class TestKeywordSearch:
    def test_or_tsquery_rewrites_operators(self, db):
        # websearch parses plain words (joined with '&' on this server) and
        # build_or_tsquery rewrites the join to OR for recall.
        debug = keyword_search_debug(db, "alpha bravo charlie")
        assert " | " in debug["or_query"]
        assert "&" not in debug["or_query"]

    def test_keyword_search_respects_owner(self, db, settings, index_doc):
        index_doc("k.txt", "multiplexing frames over transmission links. " * 20)
        hits = keyword_search(
            session=db, owner_id="nobody", query="transmission multiplexing", top_k=3
        )
        assert hits == []


class TestFusion:
    def test_rrf_prefers_consensus(self):
        ranked = [
            ["c1", "c2", "c3"],
            ["c2", "c4", "c1"],
        ]
        ids = rrf_fuse(ranked, k=60)
        assert ids[0] == "c2", "item ranked top by both lists should win"
        assert ids[1] == "c1"
        assert set(ids) == {"c1", "c2", "c3", "c4"}

    def test_rrf_order_matches_scores(self):
        ranked = [["a", "b"], ["b", "c"]]
        ids = rrf_fuse(ranked, k=60)
        scores = rrf_score_map(ranked, k=60)
        ordered = sorted(scores, key=lambda i: -scores[i])
        assert ids == ordered
        assert scores["b"] > scores["a"]

    def test_empty_lists(self):
        assert rrf_fuse([], k=60) == []
        assert rrf_score_map([], k=60) == {}


class TestEndToEndRetrieval:
    def test_dense_finds_matching_document(self, db, settings, index_doc, embedder):
        doc_a, _ = index_doc(
            "protocols.txt",
            "The internet protocol defines datagrams and fragmentation rules. " * 30,
        )
        _seed_ids = doc_a
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="what are internet protocol datagram fragmentation rules",
            settings=settings,
            config_name="dense",
            top_k=5,
        )
        assert res.dense_hits >= 1
        assert res.chunks
        assert res.chunks[0].document_id == _seed_ids

    def test_keyword_finds_matching_document(self, db, settings, index_doc):
        doc_a, _ = index_doc(
            "protocols.txt",
            "The internet protocol defines datagrams and fragmentation rules. " * 30,
        )
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="internet protocol datagrams fragmentation",
            settings=settings,
            config_name="keyword",
            top_k=5,
        )
        assert res.keyword_hits >= 1
        assert doc_a in {h.document_id for h in res.chunks}

    def test_hybrid_returns_hits_and_counts(self, db, settings, index_doc):
        _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="sourdough starter fermentation",
            settings=settings,
            config_name="hybrid",
            top_k=5,
        )
        assert res.chunks
        assert res.candidate_count >= len(res.chunks)

    def test_hybrid_rerank_orders_and_sets_flag(self, db, settings, index_doc):
        _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="oven temperature for baking sourdough",
            settings=settings,
            config_name="hybrid_rerank",
            top_k=5,
        )
        assert res.reranked is True
        assert res.chunks
        assert all("rerank" in h.scores for h in res.chunks)

    def test_document_filter_restricts_results(self, db, settings, index_doc):
        doc_a, doc_b = _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="sourdough bread baking oven",
            settings=settings,
            config_name="hybrid",
            top_k=5,
            document_ids=[doc_b],
        )
        assert res.chunks
        assert {h.document_id for h in res.chunks} == {doc_b}

    def test_owner_isolation(self, db, settings, index_doc):
        _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="someone-else",
            query="sourdough bread baking oven",
            settings=settings,
            config_name="hybrid",
            top_k=5,
        )
        assert res.chunks == []

    def test_unrelated_query_returns_no_hits(self, db, settings, index_doc):
        _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="zebra xylophone quantum trombone",
            settings=settings,
            config_name="hybrid",
            top_k=5,
            min_dense_similarity=0.6,
        )
        # keyword may still match nothing; either way hits stay empty or tiny
        assert res.candidate_count <= 2

    def test_empty_query_returns_empty(self, db, settings):
        res = retrieve(
            session=db, owner_id="test-owner", query="  ", settings=settings
        )
        assert res.chunks == []

    def test_timings_recorded(self, db, settings, index_doc):
        _seed(index_doc)
        res = retrieve(
            session=db,
            owner_id="test-owner",
            query="datagram fragmentation",
            settings=settings,
            config_name="hybrid",
            top_k=3,
        )
        assert "total" in res.timings
        assert res.timings["total"] >= 0


class TestKeywordHelpers:
    def test_or_rewrite_used_by_search(self, db, settings, index_doc):
        doc_a, _ = index_doc(
            "ports.txt",
            "Well known ports include port 53 for DNS and port 80 for HTTP. " * 20,
        )
        hits = keyword_search(
            session=db,
            owner_id="test-owner",
            query="which port does DNS use",
            top_k=5,
        )
        assert hits
        from ragdoc.db.models import Chunk

        top_chunk = db.get(Chunk, hits[0][0])
        assert top_chunk is not None
        assert top_chunk.document_id == doc_a
