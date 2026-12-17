"""End-to-end retrieval pipeline: dense + keyword -> fusion -> reranking.

Supported named configurations (used by the evaluation framework):

* ``dense``        - vector search only, cosine-similarity threshold
* ``keyword``      - PostgreSQL full-text search only
* ``hybrid``       - dense + keyword fused with Reciprocal Rank Fusion
* ``hybrid_rerank``- hybrid candidates re-ranked by a cross-encoder, with a
                     relevance-score threshold on the reranker output
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.config import Settings, get_settings
from ragdoc.db.models import Chunk, Document
from ragdoc.db.session import get_session_factory
from ragdoc.embeddings import get_embedder
from ragdoc.logging_conf import get_logger
from ragdoc.retrieval.fusion import rrf_fuse, rrf_score_map
from ragdoc.retrieval.keyword import keyword_search
from ragdoc.retrieval.reranker import get_reranker, reranker_ready
from ragdoc.retrieval.types import RetrievalResult, RetrievedChunk
from ragdoc.vectorstore import get_vector_store

logger = get_logger(__name__)

PRESET_NAMES = ("dense", "keyword", "hybrid", "hybrid_rerank")


@dataclass
class RetrievalConfig:
    name: str = "hybrid_rerank"
    use_dense: bool = True
    use_keyword: bool = True
    use_rerank: bool = True
    top_k: int = 8
    dense_top_k: int = 40
    keyword_top_k: int = 40
    rerank_candidates: int = 40
    min_dense_similarity: float = 0.25
    min_rerank_score: float = 0.10

    @classmethod
    def from_settings(cls, settings: Settings, name: str | None = None) -> "RetrievalConfig":
        name = name or "hybrid_rerank"
        if name not in PRESET_NAMES:
            raise ValueError(f"Unknown retrieval config '{name}'. Valid: {PRESET_NAMES}")
        base = cls(
            name=name,
            top_k=settings.top_k,
            dense_top_k=settings.dense_top_k,
            keyword_top_k=settings.keyword_top_k,
            rerank_candidates=settings.rerank_candidates,
            min_dense_similarity=settings.min_dense_similarity,
            min_rerank_score=settings.min_rerank_score,
        )
        if name == "dense":
            base.use_keyword = False
            base.use_rerank = False
        elif name == "keyword":
            base.use_dense = False
            base.use_rerank = False
        elif name == "hybrid":
            base.use_rerank = False
        return base


@dataclass
class _Candidate:
    chunk_id: str
    scores: dict[str, float] = field(default_factory=dict)


class RetrievalPipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        owner_id: str,
        document_ids: list[str] | None = None,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        config = config or RetrievalConfig.from_settings(self.settings)
        result = RetrievalResult(query=query, config_name=config.name)
        query = (query or "").strip()
        if not query:
            result.notes.append("empty query")
            return result

        session = get_session_factory()()
        try:
            dense_order: list[str] = []
            dense_sims: dict[str, float] = {}
            keyword_order: list[str] = []
            keyword_ranks: dict[str, float] = {}

            # ---------------- dense stage ----------------
            if config.use_dense:
                t0 = time.perf_counter()
                embedder = get_embedder()
                vec = embedder.embed_one(query)
                store = get_vector_store()
                hits = store.query(
                    vec,
                    top_k=config.dense_top_k,
                    owner_id=owner_id,
                    document_ids=document_ids,
                )
                kept = [h for h in hits if h.similarity >= config.min_dense_similarity]
                dropped = len(hits) - len(kept)
                if dropped:
                    result.notes.append(
                        f"{dropped} dense hits below similarity threshold "
                        f"{config.min_dense_similarity:.2f} were dropped"
                    )
                for h in kept:
                    dense_order.append(h.chunk_id)
                    dense_sims[h.chunk_id] = h.similarity
                result.dense_hits = len(dense_order)
                result.timings["dense"] = time.perf_counter() - t0

            # ---------------- keyword stage ----------------
            if config.use_keyword:
                t0 = time.perf_counter()
                kw = keyword_search(
                    session,
                    query,
                    top_k=config.keyword_top_k,
                    owner_id=owner_id,
                    document_ids=document_ids,
                )
                for chunk_id, rank in kw:
                    keyword_order.append(chunk_id)
                    keyword_ranks[chunk_id] = rank
                result.keyword_hits = len(keyword_order)
                result.timings["keyword"] = time.perf_counter() - t0

            if not dense_order and not keyword_order:
                result.notes.append("no candidates matched the query")
                return result

            # ---------------- fusion ----------------
            t0 = time.perf_counter()
            rank_lists = [lst for lst in (dense_order, keyword_order) if lst]
            if len(rank_lists) == 1:
                fused_order = list(rank_lists[0])
                fused_scores = {cid: 1.0 / (60 + i + 1) for i, cid in enumerate(fused_order)}
            else:
                fused_order = rrf_fuse(rank_lists)
                fused_scores = rrf_score_map(rank_lists)
            result.candidate_count = len(fused_order)
            result.timings["fusion"] = time.perf_counter() - t0

            # Load chunk rows from PostgreSQL (source of truth for text).
            candidates = self._load_chunks(session, fused_order)
            for cid in fused_order:
                if cid not in candidates:
                    result.notes.append(f"chunk {cid} missing from database (skipped)")

            ordered_ids = [cid for cid in fused_order if cid in candidates]

            # ---------------- reranking ----------------
            if config.use_rerank and len(ordered_ids) > 1:
                if not reranker_ready():
                    result.notes.append(
                        "reranker model missing (run scripts/download_models.py); "
                        "returning fusion order without reranking"
                    )
                    config.use_rerank = False
                else:
                    t0 = time.perf_counter()
                    shortlist = ordered_ids[: config.rerank_candidates]
                    passages = [candidates[cid].text for cid in shortlist]
                    scores = get_reranker().score(query, passages.tolist() if hasattr(passages, "tolist") else passages)
                    pairs = list(zip(shortlist, scores.tolist()))
                    pairs.sort(key=lambda p: -p[1])
                    reranked: list[str] = []
                    below = 0
                    for cid, score in pairs:
                        if score < config.min_rerank_score:
                            below += 1
                            continue
                        reranked.append(cid)
                        candidates[cid].scores["rerank"] = float(score)
                    if below:
                        result.notes.append(
                            f"{below} candidates below rerank threshold "
                            f"{config.min_rerank_score:.2f} were dropped"
                        )
                    ordered_ids = reranked
                    result.reranked = True
                    result.timings["rerank"] = time.perf_counter() - t0

            final_ids = ordered_ids[: config.top_k]

            # ---------------- assemble ----------------
            for rank, cid in enumerate(final_ids, start=1):
                row = candidates[cid]
                scores: dict[str, float] = {"rrf": fused_scores.get(cid, 0.0)}
                if cid in dense_sims:
                    scores["dense_similarity"] = dense_sims[cid]
                if cid in keyword_ranks:
                    scores["keyword_rank"] = keyword_ranks[cid]
                scores.update(row.scores)
                result.chunks.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        document_id=row.document_id,
                        filename=row.filename,
                        title=row.title,
                        text=row.text,
                        chunk_index=row.chunk_index,
                        page_start=row.page_start,
                        page_end=row.page_end,
                        section=row.section,
                        rank=rank,
                        scores=scores,
                    )
                )
            result.timings["total"] = sum(result.timings.values())
            return result
        finally:
            session.close()

    # ------------------------------------------------------------------
    @staticmethod
    def _load_chunks(session: Session, chunk_ids: list[str]) -> dict[str, RetrievedChunk]:
        if not chunk_ids:
            return {}
        stmt = (
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.id.in_(chunk_ids))
        )
        out: dict[str, RetrievedChunk] = {}
        for chunk, doc in session.execute(stmt).all():
            out[chunk.id] = RetrievedChunk(
                chunk_id=chunk.id,
                document_id=doc.id,
                filename=doc.filename,
                title=doc.title,
                text=chunk.text,
                chunk_index=chunk.chunk_index,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section=chunk.section,
            )
        return out


def get_retrieval_pipeline() -> RetrievalPipeline:
    return RetrievalPipeline()


def retrieve(
    query: str,
    owner_id: str,
    *,
    session: Session | None = None,
    settings: Settings | None = None,
    config_name: str = "hybrid",
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    min_dense_similarity: float | None = None,
) -> RetrievalResult:
    """One-shot hybrid retrieval helper (scripts, tests, analysis tools).

    ``session`` is accepted for call-site convenience but unused: the
    pipeline opens its own session, so callers must have committed their
    writes before calling.
    """
    settings = settings or get_settings()
    config = RetrievalConfig.from_settings(settings, config_name)
    if top_k is not None:
        config.top_k = top_k
    if min_dense_similarity is not None:
        config.min_dense_similarity = min_dense_similarity
    pipeline = RetrievalPipeline(settings)
    return pipeline.retrieve(
        query=query, owner_id=owner_id, document_ids=document_ids, config=config
    )
