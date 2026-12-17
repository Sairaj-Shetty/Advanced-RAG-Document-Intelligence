"""Result fusion for hybrid retrieval."""

from __future__ import annotations


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion over multiple ranked id lists.

    RRF is parameter-free and score-scale free, which makes it appropriate for
    fusing cosine similarities from dense retrieval with ts_rank_cd scores from
    PostgreSQL full-text search (their native scores are not comparable).
    """
    scores: dict[str, float] = {}
    seen_order: list[str] = []
    for ranked in rank_lists:
        for rank, item_id in enumerate(ranked, start=1):
            if item_id not in scores:
                seen_order.append(item_id)
                scores[item_id] = 0.0
            scores[item_id] += 1.0 / (k + rank)
    seen_order.sort(key=lambda i: -scores[i])  # stable: ties keep first-seen order
    return seen_order


def rrf_score_map(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranked in rank_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores
