"""Evidence context construction for grounded answering."""

from __future__ import annotations

from dataclasses import dataclass

from ragdoc.retrieval.types import RetrievedChunk


@dataclass
class EvidenceBlock:
    key: str  # e.g. "E1"
    chunk: RetrievedChunk

    @property
    def header(self) -> str:
        parts = [self.chunk.filename]
        if self.chunk.page_start is not None:
            if (
                self.chunk.page_end is not None
                and self.chunk.page_end != self.chunk.page_start
            ):
                parts.append(f"pages {self.chunk.page_start}-{self.chunk.page_end}")
            else:
                parts.append(f"page {self.chunk.page_start}")
        if self.chunk.section:
            parts.append(f"section: {self.chunk.section}")
        if self.chunk.title and self.chunk.title != self.chunk.filename:
            parts.append(f"title: {self.chunk.title}")
        return " | ".join(parts)

    def render(self, max_chars: int | None = None) -> str:
        text = self.chunk.text
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + " …"
        return f"[{self.key}] {self.header}\n{text}"


def build_evidence(chunks: list[RetrievedChunk], max_chars: int = 6000) -> list[EvidenceBlock]:
    """Select and truncate evidence blocks so the context fits ``max_chars``.

    The top-ranked chunk is always included (truncated if needed).
    """
    blocks: list[EvidenceBlock] = []
    used = 0
    for i, chunk in enumerate(chunks, start=1):
        block = EvidenceBlock(key=f"E{i}", chunk=chunk)
        header_len = len(block.header) + 8
        remaining = max_chars - used
        if remaining <= header_len + 40 and blocks:
            break
        budget = max_chars - used - header_len - 8
        if budget < len(chunk.text) and budget > 200:
            # truncate this block and stop adding more
            clipped = chunk.text[:budget]
            clipped = clipped.rsplit(" ", 1)[0] + " …"
            block.chunk = RetrievedChunk(**{**chunk.__dict__, "text": clipped})
            blocks.append(block)
            used = max_chars
            break
        blocks.append(block)
        used += header_len + len(block.chunk.text)
    return blocks


def render_evidence(blocks: list[EvidenceBlock]) -> str:
    return "\n\n".join(b.render() for b in blocks)


def evidence_map(blocks: list[EvidenceBlock]) -> dict[str, EvidenceBlock]:
    return {b.key: b for b in blocks}
