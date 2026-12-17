"""Tests for chunking strategies, overlap and metadata preservation."""

from __future__ import annotations

import pytest

from ragdoc.chunking import ChunkingConfig, chunk_document
from ragdoc.chunking.base import build_flat_doc
from ragdoc.chunking.recursive import split_offsets
from ragdoc.ingestion.extractors import Segment, ExtractedDocument


def _doc(text: str, pages: list[tuple[int, int, int]] | None = None) -> ExtractedDocument:
    seg = Segment(text=text, page=None, section=None)
    extracted = ExtractedDocument(segments=[seg], page_count=None)
    return extracted


class TestConfig:
    def test_defaults_valid(self):
        cfg = ChunkingConfig()
        assert cfg.strategy == "recursive"

    def test_overlap_must_be_smaller_than_size(self):
        with pytest.raises(ValueError, match="overlap"):
            ChunkingConfig(chunk_size=100, overlap=100)

    def test_negative_overlap_rejected(self):
        with pytest.raises(ValueError):
            ChunkingConfig(overlap=-1)

    def test_invalid_strategy_rejected_by_factory(self):
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            chunk_document(_doc("hello"), ChunkingConfig(strategy="magic"))


class TestFixed:
    def test_size_and_overlap(self):
        text = ("word " * 400).strip()
        cfg = ChunkingConfig(strategy="fixed", chunk_size=100, overlap=20, min_size=10)
        chunks = chunk_document(_doc(text), cfg)
        assert len(chunks) > 3
        for c in chunks:
            assert len(c.text) <= 100
        # consecutive chunks overlap
        assert chunks[0].char_end > chunks[1].char_start

    def test_offsets_slice_original_text(self):
        text = "alpha beta gamma delta " * 100
        chunks = chunk_document(_doc(text), ChunkingConfig(strategy="fixed", chunk_size=64, overlap=8, min_size=5))
        flat = build_flat_doc(_doc(text))
        for c in chunks:
            assert flat.text[c.char_start : c.char_end] == c.text


class TestRecursive:
    def test_respects_chunk_size(self):
        text = "\n\n".join(f"Paragraph {'x' * 20} number {i} with some trailing words." for i in range(60))
        cfg = ChunkingConfig(strategy="recursive", chunk_size=200, overlap=40, min_size=30)
        chunks = chunk_document(_doc(text), cfg)
        assert len(chunks) >= 5
        for c in chunks:
            assert len(c.text) <= cfg.chunk_size

    def test_overlap_between_chunks(self):
        text = "sentence one is here. " * 200
        cfg = ChunkingConfig(strategy="recursive", chunk_size=150, overlap=30, min_size=20)
        chunks = chunk_document(_doc(text), cfg)
        assert len(chunks) >= 3
        # overlapping offsets: next chunk starts before previous ends
        assert chunks[1].char_start < chunks[0].char_end

    def test_split_offsets_contiguous(self):
        text = "abcdef" * 100
        spans = split_offsets(text, 0, len(text), max_size=50)
        assert spans[0][0] == 0
        assert spans[-1][1] == len(text)
        for start, end in spans:
            assert end - start <= 50, "no span may exceed max_size"
        for (s1, e1), (s2, _e2) in zip(spans, spans[1:]):
            assert e1 == s2, "spans must be contiguous"


class TestStructure:
    def test_markdown_headings_create_sections(self):
        text = (
            "# Intro\n\nAlpha content about rivers.\n\n"
            "## Details\n\nBeta content about lakes.\n\n"
            "# Methods\n\nGamma content about soil.\n"
        )
        cfg = ChunkingConfig(strategy="structure", chunk_size=400, overlap=20, min_size=10)
        chunks = chunk_document(_doc(text), cfg)
        sections = {c.section for c in chunks}
        assert any(s and "Intro" in s for s in sections)
        assert any(s and "Details" in s for s in sections)
        assert any(s and "Methods" in s for s in sections)

    def test_numbered_headings_rfc_style(self):
        text = (
            "1.  Introduction\nThis is the introduction text.\n\n"
            "2.  Protocol Description\nThe protocol works as follows.\n\n"
            "2.1  Format\nFields are laid out in order.\n"
        )
        cfg = ChunkingConfig(strategy="structure", chunk_size=400, overlap=10, min_size=5)
        chunks = chunk_document(_doc(text), cfg)
        sections = " | ".join(str(c.section) for c in chunks)
        assert "Introduction" in sections
        assert "Protocol Description" in sections

    def test_page_metadata_survives_chunking(self):
        # 3 "pages" via segments
        extracted = ExtractedDocument(
            segments=[
                Segment(text="page one content " * 30, page=1, section=None),
                Segment(text="page two content " * 30, page=2, section=None),
                Segment(text="page three content " * 30, page=3, section=None),
            ],
            page_count=3,
        )
        cfg = ChunkingConfig(strategy="recursive", chunk_size=120, overlap=20, min_size=20)
        chunks = chunk_document(extracted, cfg)
        pages = [c.page_start for c in chunks]
        assert pages == sorted(pages), "pages must be non-decreasing"
        assert pages[0] == 1
        assert pages[-1] == 3

    def test_structure_chunking_keeps_pages(self):
        extracted = ExtractedDocument(
            segments=[
                Segment(text="# Head A\n\n" + "alpha content here. " * 20, page=1, section="Head A"),
                Segment(text="# Head B\n\n" + "beta content there. " * 20, page=2, section="Head B"),
            ],
            page_count=2,
        )
        cfg = ChunkingConfig(strategy="structure", chunk_size=300, overlap=30, min_size=20)
        chunks = chunk_document(extracted, cfg)
        assert {c.page_start for c in chunks} >= {1, 2}
        assert all(c.section in ("Head A", "Head B", "Document") for c in chunks)

    def test_chunk_indices_are_sequential(self):
        text = "\n\n".join(f"Section {i}.\n" + ("filler content " * 40) for i in range(10))
        chunks = chunk_document(_doc(text), ChunkingConfig(strategy="recursive", chunk_size=200, overlap=30, min_size=20))
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


class TestFlatDoc:
    def test_page_for_offset(self):
        extracted = ExtractedDocument(
            segments=[
                Segment(text="aaaa", page=1),
                Segment(text="bbbb", page=2),
            ]
        )
        flat = build_flat_doc(extracted)
        assert flat.page_for_offset(0) == 1
        assert flat.page_for_offset(len("aaaa\n\n") + 1) == 2
