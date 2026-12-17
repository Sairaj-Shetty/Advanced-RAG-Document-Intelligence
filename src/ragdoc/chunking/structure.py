"""Structure-aware (heading-based) chunking.

Sections are derived from:

* font-size/heading-style information captured by the PDF/DOCX extractors
  (``FlatDoc.section_spans``), or
* line-level heuristics for plain text (markdown `#`, numbered RFC-style
  headings such as ``3.2.  Format``, and short ALL-CAPS headings).

Sections shorter than ``min_size`` are merged with a neighbour; oversized
sections are split with the recursive splitter so no chunk ever crosses a
section boundary.
"""

from __future__ import annotations

import re

from ragdoc.chunking.base import ChunkText, ChunkingConfig, FlatDoc, estimate_tokens
from ragdoc.chunking.recursive import merge_with_overlap, split_offsets

_MD_HEADING = re.compile(r"^(#{1,6})\s+(\S.*)$")
_NUMBERED_HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z].{0,90})$")
_CAPS_HEADING = re.compile(r"^([A-Z][A-Z0-9][A-Z0-9 ,&/()\-']{2,60})$")

Section = tuple[str, int, int]  # (title, start, end)


def _detect_line_headings(doc: FlatDoc) -> list[Section]:
    text = doc.text
    lines = text.split("\n")
    offset = 0
    sections: list[Section] = []
    current_title = "Document"
    current_start = 0
    saw_heading = False

    for line in lines:
        line_end = offset + len(line)
        stripped = line.strip()
        title: str | None = None
        if stripped:
            m = _MD_HEADING.match(stripped)
            if m:
                title = f"{m.group(1)} {m.group(2)}".strip()
            elif _NUMBERED_HEADING.match(stripped) and len(stripped) <= 100:
                title = stripped
            elif _CAPS_HEADING.match(stripped) and not stripped.endswith((".", ",")):
                title = stripped
        if title is not None:
            if saw_heading or current_start < offset:
                sections.append((current_title, current_start, offset))
            current_title = title
            current_start = offset
            saw_heading = True
        offset = line_end + 1  # + newline

    if current_start < len(text):
        sections.append((current_title, current_start, len(text)))

    # Drop leading empty/preamble section if it is only whitespace.
    cleaned: list[Section] = []
    for title, start, end in sections:
        if not cleaned and not text[start:end].strip():
            continue
        cleaned.append((title, start, end))
    return cleaned if any(t != "Document" for t, _, _ in cleaned) else [
        ("Document", 0, len(text))
    ]


def _sections_from_spans(doc: FlatDoc) -> list[Section]:
    merged: list[Section] = []
    for span in doc.section_spans:
        if merged and merged[-1][0] == span.section and merged[-1][2] >= span.start:
            # extend previous (also covers repeated identical section names)
            title, start, _ = merged[-1]
            merged[-1] = (title, start, max(merged[-1][2], span.end))
        else:
            merged.append((span.section, span.start, span.end))
    if not merged:
        return _detect_line_headings(doc)

    sections: list[Section] = []
    pos = 0
    for title, start, end in merged:
        if start > pos:
            # text before the first heading / between headings
            pre_title = "Document" if not sections else sections[-1][0]
            sections.append((pre_title, pos, start))
        sections.append((title, start, end))
        pos = max(pos, end)
    if pos < len(doc.text):
        pre_title = "Document" if not sections else sections[-1][0]
        sections.append((pre_title, pos, len(doc.text)))

    cleaned = [s for s in sections if doc.text[s[1] : s[2]].strip()]
    return cleaned or [("Document", 0, len(doc.text))]


def _merge_tiny(sections: list[Section], text: str, config: ChunkingConfig) -> list[Section]:
    out: list[Section] = []
    for title, start, end in sections:
        if out and (end - start) < config.min_size:
            prev_title, prev_start, prev_end = out[-1]
            if prev_end == start and (end - prev_start) <= config.chunk_size:
                out[-1] = (prev_title, prev_start, end)
                continue
        out.append((title, start, end))
    # Second pass: absorb tiny leading sections into the following one.
    final: list[Section] = []
    for title, start, end in out:
        if final and (end - start) < config.min_size:
            _, f_start, _ = final[-1]
            if (end - f_start) <= config.chunk_size:
                f_title, f_start, _ = final[-1]
                final[-1] = (f_title, f_start, end)
                continue
        final.append((title, start, end))
    return final


def chunk_structure(doc: FlatDoc, config: ChunkingConfig) -> list[ChunkText]:
    text = doc.text
    sections = _sections_from_spans(doc) if doc.section_spans else _detect_line_headings(doc)
    sections = _merge_tiny(sections, text, config)

    target = max(config.chunk_size - config.overlap, config.min_size)
    chunks: list[ChunkText] = []
    index = 0
    for title, sec_start, sec_end in sections:
        sec_len = sec_end - sec_start
        if sec_len <= config.chunk_size:
            spans = [(sec_start, sec_end)]
        else:
            spans = split_offsets(text, sec_start, sec_end, target)
            spans = merge_with_overlap(text, spans, config.chunk_size, config.overlap)
        for start, end in spans:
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
                    section=title,
                    token_count=estimate_tokens(piece),
                )
            )
            index += 1
    return chunks
