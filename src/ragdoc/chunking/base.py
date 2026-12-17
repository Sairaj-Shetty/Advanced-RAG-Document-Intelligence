"""Shared chunking types.

The extractors produce ordered :class:`~ragdoc.ingestion.extractors.Segment`
objects. :func:`build_flat_doc` concatenates them into a single character
buffer while remembering which character ranges came from which page and
section, so every chunk can carry accurate source metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - avoids a circular import at runtime
    from ragdoc.ingestion.extractors import ExtractedDocument


@dataclass
class ChunkText:
    text: str
    chunk_index: int
    char_start: int
    char_end: int
    page_start: int | None = None
    page_end: int | None = None
    section: str | None = None
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class ChunkingConfig:
    strategy: str = "recursive"
    chunk_size: int = 800
    overlap: int = 150
    min_size: int = 100

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.overlap < 0:
            raise ValueError("overlap must be >= 0")
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        if self.min_size <= 0:
            raise ValueError("min_size must be positive")

    @classmethod
    def from_settings(cls, settings) -> "ChunkingConfig":  # type: ignore[no-untyped-def]
        return cls(
            strategy=settings.chunking_strategy,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            min_size=settings.chunk_min_size,
        )


@dataclass
class PageSpan:
    start: int
    end: int
    page: int | None


@dataclass
class SectionSpan:
    start: int
    end: int
    section: str


@dataclass
class FlatDoc:
    """Full document text plus page/section offset maps."""

    text: str
    page_spans: list[PageSpan] = field(default_factory=list)
    section_spans: list[SectionSpan] = field(default_factory=list)

    def page_for_offset(self, offset: int) -> int | None:
        for span in self.page_spans:
            if span.start <= offset < span.end:
                return span.page
        if self.page_spans and offset >= self.page_spans[-1].end:
            return self.page_spans[-1].page
        return None

    def section_for_offset(self, offset: int) -> str | None:
        best: str | None = None
        for span in self.section_spans:
            if span.start <= offset < span.end:
                best = span.section
            elif offset >= span.end:
                best = span.section
        return best


def build_flat_doc(extracted: ExtractedDocument, separator: str = "\n\n") -> FlatDoc:
    parts: list[str] = []
    page_spans: list[PageSpan] = []
    section_spans: list[SectionSpan] = []
    cursor = 0
    for i, seg in enumerate(extracted.segments):
        if i > 0:
            parts.append(separator)
            cursor += len(separator)
        start = cursor
        parts.append(seg.text)
        cursor += len(seg.text)
        page_spans.append(PageSpan(start=start, end=cursor, page=seg.page))
        if seg.section:
            section_spans.append(SectionSpan(start=start, end=cursor, section=seg.section))
    return FlatDoc(text="".join(parts), page_spans=page_spans, section_spans=section_spans)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate based on whitespace-separated words."""
    return len(re.findall(r"\S+", text))


def snap_end(text: str, end: int, window: int = 60) -> int:
    """Snap a hard cut position to the last whitespace inside `window` chars."""
    if end >= len(text):
        return len(text)
    lo = max(0, end - window)
    segment = text[lo:end]
    idx = max(segment.rfind(" "), segment.rfind("\n"), segment.rfind("\t"))
    if idx == -1:
        return end
    return lo + idx + 1
