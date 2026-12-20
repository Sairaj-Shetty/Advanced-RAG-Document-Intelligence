"""Chunking strategy factory."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ragdoc.chunking.base import ChunkText, ChunkingConfig, FlatDoc, build_flat_doc
from ragdoc.chunking.fixed import chunk_fixed
from ragdoc.chunking.recursive import chunk_recursive
from ragdoc.chunking.structure import chunk_structure

if TYPE_CHECKING:  # pragma: no cover - avoids a circular import at runtime
    from ragdoc.ingestion.extractors import ExtractedDocument

STRATEGIES = {
    "fixed": chunk_fixed,
    "recursive": chunk_recursive,
    "structure": chunk_structure,
}


def chunk_document(
    extracted: ExtractedDocument, config: ChunkingConfig | None = None
) -> list[ChunkText]:
    config = config or ChunkingConfig()
    if config.strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunking strategy '{config.strategy}'. Valid: {sorted(STRATEGIES)}")
    doc = build_flat_doc(extracted)
    chunks = STRATEGIES[config.strategy](doc, config)
    if not chunks:
        raise ValueError("Chunking produced no chunks (empty document?).")
    return chunks
