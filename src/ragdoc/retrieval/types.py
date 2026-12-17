"""Retrieval result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    title: str | None
    text: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    section: str | None
    rank: int = 0
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "title": self.title,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "rank": self.rank,
            "scores": self.scores,
        }


@dataclass
class RetrievalResult:
    query: str
    config_name: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    candidate_count: int = 0
    dense_hits: int = 0
    keyword_hits: int = 0
    reranked: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "config": self.config_name,
            "candidate_count": self.candidate_count,
            "dense_hits": self.dense_hits,
            "keyword_hits": self.keyword_hits,
            "reranked": self.reranked,
            "timings_ms": {k: round(v * 1000, 2) for k, v in self.timings.items()},
            "notes": self.notes,
            "chunks": [c.to_dict() for c in self.chunks],
        }
