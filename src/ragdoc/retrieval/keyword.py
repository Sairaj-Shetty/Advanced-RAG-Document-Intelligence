"""Keyword retrieval using PostgreSQL full-text search.

PostgreSQL's GIN-indexed ``tsvector`` column gives a persistent, production-grade
keyword ranking stage (``ts_rank_cd``) without keeping an in-memory index in
sync with the database.

The parsed ``websearch_to_tsquery`` expression is rewritten from AND ('&') to
OR ('|'): ranking still favours documents matching more query terms, but a
long natural-language question does not require every single term to appear in
one chunk (which would tank recall on real questions).
"""

from __future__ import annotations

from sqlalchemy import Text, func, select, text
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.orm import Session

from ragdoc.db.models import Chunk


def build_or_tsquery(query: str):
    """PostgreSQL expression: websearch tsquery with '&' rewritten to '|'."""
    parsed = func.cast(func.websearch_to_tsquery("english", query), Text)
    return func.cast(func.replace(parsed, " & ", " | "), TSQUERY)


def keyword_search(
    session: Session,
    query: str,
    top_k: int = 40,
    owner_id: str | None = None,
    document_ids: list[str] | None = None,
) -> list[tuple[str, float]]:
    """Return ``[(chunk_id, rank)]`` ordered by descending ts_rank_cd."""
    tsquery = build_or_tsquery(query)
    rank = func.ts_rank_cd(Chunk.tsv, tsquery)
    stmt = select(Chunk.id, rank.label("rank")).where(Chunk.tsv.op("@@")(tsquery))
    if owner_id:
        stmt = stmt.where(Chunk.owner_id == owner_id)
    if document_ids:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))
    stmt = stmt.order_by(rank.desc()).limit(top_k)
    rows = session.execute(stmt).all()
    return [(row[0], float(row[1])) for row in rows]


def keyword_search_debug(session: Session, query: str) -> dict:
    """Show the parsed tsquery (for API debugging/testing)."""
    base = str(
        session.execute(text("SELECT websearch_to_tsquery('english', :q)"), {"q": query}).scalar()
    )
    or_expr = str(
        session.execute(
            text("SELECT replace(websearch_to_tsquery('english', :q)::text, ' & ', ' | ')::tsquery"),
            {"q": query},
        ).scalar()
    )
    return {"websearch": base, "or_query": or_expr}
