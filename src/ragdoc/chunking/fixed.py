"""Fixed-size window chunking with overlap."""

from __future__ import annotations

from ragdoc.chunking.base import ChunkText, ChunkingConfig, FlatDoc, estimate_tokens, snap_end


def chunk_fixed(doc: FlatDoc, config: ChunkingConfig) -> list[ChunkText]:
    text = doc.text
    size = config.chunk_size
    step = size - config.overlap
    chunks: list[ChunkText] = []
    start = 0
    index = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = snap_end(text, end)
            if end <= start:
                end = min(start + size, len(text))
        piece = text[start:end].strip()
        if piece:
            abs_start = text.find(piece, start, end)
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
            index += 1
        if end >= len(text):
            break
        start += step
    return chunks
