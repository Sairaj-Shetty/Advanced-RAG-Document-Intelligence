"""Recursive character chunking (separator-hierarchy splitting with overlap).

All splits are tracked as offsets into the original document text, so page and
section metadata recovered from :class:`~ragdoc.chunking.base.FlatDoc` stays
exact even after merging and overlap.
"""

from __future__ import annotations

from ragdoc.chunking.base import ChunkText, ChunkingConfig, FlatDoc, estimate_tokens

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

Span = tuple[int, int]


def _hard_cuts(start: int, end: int, max_size: int) -> list[Span]:
    return [(i, min(i + max_size, end)) for i in range(start, end, max_size)]


def split_offsets(
    text: str, start: int, end: int, max_size: int, separators: list[str] | None = None
) -> list[Span]:
    """Split ``text[start:end]`` into contiguous spans no longer than ``max_size``."""
    separators = DEFAULT_SEPARATORS if separators is None else separators
    length = end - start
    if length <= max_size:
        return [(start, end)] if length > 0 else []
    if not separators:
        return _hard_cuts(start, end, max_size)

    sep = separators[0]
    rest = separators[1:]
    if sep == "":
        return _hard_cuts(start, end, max_size)

    # Build contiguous units: each unit ends right after its separator.
    units: list[Span] = []
    pos = start
    idx = text.find(sep, pos, end)
    while idx != -1 and idx + len(sep) <= end:
        units.append((pos, idx + len(sep)))
        pos = idx + len(sep)
        idx = text.find(sep, pos, end)
    if pos < end:
        units.append((pos, end))
    if not units:
        return _hard_cuts(start, end, max_size)

    groups: list[list[Span]] = []
    current: list[Span] = []
    current_len = 0
    for unit in units:
        unit_len = unit[1] - unit[0]
        if unit_len > max_size:
            if current:
                groups.append(current)
                current, current_len = [], 0
            for sub_start, sub_end in split_offsets(text, unit[0], unit[1], max_size, rest):
                groups.append([(sub_start, sub_end)])
            continue
        if current_len + unit_len <= max_size:
            current.append(unit)
            current_len += unit_len
        else:
            if current:
                groups.append(current)
            current = [unit]
            current_len = unit_len
    if current:
        groups.append(current)

    return [(g[0][0], g[-1][1]) for g in groups]


def merge_with_overlap(
    text: str, spans: list[Span], chunk_size: int, overlap: int, reserve_overlap: bool = True
) -> list[Span]:
    """Turn raw spans into final chunk spans with an overlap tail.

    When ``reserve_overlap`` is True the caller already limited span size to
    ``chunk_size - overlap``; otherwise spans may reach ``chunk_size`` and the
    overlap makes a block up to ``chunk_size + overlap`` characters long.
    """
    out: list[Span] = []
    prev_end: int | None = None
    for start, end in spans:
        block_start = start
        if prev_end is not None and overlap > 0:
            block_start = max(start - overlap, 0)
            if block_start < start:
                # snap forward to whitespace so overlap starts at a word boundary
                ws = text.find(" ", block_start, start)
                if ws != -1:
                    block_start = ws + 1
        if block_start < (prev_end or 0) and out:
            # keep overlap region only once
            block_start = max(block_start, out[-1][0])
        if prev_end is not None and block_start >= end:
            block_start = start
        out.append((block_start, end))
        prev_end = end
    return out


def chunk_recursive(doc: FlatDoc, config: ChunkingConfig) -> list[ChunkText]:
    text = doc.text
    target = max(config.chunk_size - config.overlap, config.min_size)
    spans = split_offsets(text, 0, len(text), target)
    spans = merge_with_overlap(text, spans, config.chunk_size, config.overlap)

    chunks: list[ChunkText] = []
    for index, (start, end) in enumerate(spans):
        piece = text[start:end].strip()
        if not piece:
            continue
        abs_start = start + (len(text[start:end]) - len(text[start:end].lstrip()))
        abs_end = abs_start + len(piece)
        chunks.append(
            ChunkText(
                text=piece,
                chunk_index=index,
                char_start=abs_start,
                char_end=abs_end,
                page_start=doc.page_for_offset(abs_start),
                page_end=doc.page_for_offset(max(abs_end - 1, abs_start)),
                section=doc.section_for_offset(abs_start),
                token_count=estimate_tokens(piece),
            )
        )
    # Re-index after empty-chunk filtering.
    for i, c in enumerate(chunks):
        c.chunk_index = i
    return chunks
