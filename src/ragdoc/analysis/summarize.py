"""Document summarization.

Extractive default: sentence embeddings form a centroid of the document;
sentences are picked with Maximal Marginal Relevance (MMR) for relevance and
diversity, then re-ordered by document position. Each summary sentence keeps
its source chunk id / page / section so the UI can show citations.

LLM path (when an OpenAI-compatible provider is configured): the same evidence
block + citation contract as question answering is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.config import get_settings
from ragdoc.db.models import Chunk, Document
from ragdoc.embeddings import get_embedder
from ragdoc.generation.context import build_evidence, render_evidence
from ragdoc.generation.llm import ExtractiveProvider, LLMProvider
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

SYSTEM_SUMMARY = (
    "You summarize documents for a retrieval-augmented platform. "
    "Use ONLY the numbered evidence blocks. Every sentence of the summary that "
    "restates evidence must end with a citation like [E1]. "
    "If the evidence is inadequate, reply 'INSUFFICIENT EVIDENCE: ...'. "
    "Do not invent facts, numbers or document names."
)


@dataclass
class TextRef:
    chunk_id: str
    page_start: int | None
    page_end: int | None
    section: str | None
    filename: str
    text: str


def _sentences(text: str) -> list[str]:
    return [s for s in (p.strip() for p in _SENT_RE.split(text)) if len(s) >= 40]


def extractive_key_sentences(
    refs: list[TextRef], embedder, max_sentences: int = 8, mmr_lambda: float = 0.7
) -> list[tuple[float, TextRef, str]]:
    """Centroid + MMR sentence selection. Returns (score, ref, sentence)."""
    items: list[tuple[TextRef, str]] = []
    for ref in refs:
        for sent in _sentences(ref.text):
            items.append((ref, sent))
    if not items:
        return []
    if len(items) > 250:
        items = items[:250]

    vectors = embedder.embed([s for _, s in items])
    centroid = vectors.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    relevance = vectors @ centroid

    selected: list[int] = []
    scores: list[float] = []
    remaining = list(range(len(items)))
    while remaining and len(selected) < max_sentences:
        best_idx, best_score = -1, -1e9
        for idx in remaining:
            div = 0.0
            if selected:
                div = max(float(vectors[idx] @ vectors[j]) for j in selected)
            score = mmr_lambda * float(relevance[idx]) - (1 - mmr_lambda) * div
            if score > best_score:
                best_score, best_idx = score, idx
        selected.append(best_idx)
        scores.append(best_score)
        remaining.remove(best_idx)

    order = sorted(range(len(selected)), key=lambda i: (items[selected[i]][0].chunk_id, i))
    return [
        (scores[i], items[selected[i]][0], items[selected[i]][1]) for i in order
    ]


def _load_refs(session: Session, document_id: str, owner_id: str, cap: int = 400) -> tuple[Document, list[TextRef]]:
    doc = session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
        from ragdoc.conversation.manager import NotFoundError

        raise NotFoundError(f"document {document_id} not found")
    rows = session.execute(
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
        .limit(cap)
    ).scalars().all()
    refs = [
        TextRef(
            chunk_id=r.id,
            page_start=r.page_start,
            page_end=r.page_end,
            section=r.section,
            filename=doc.filename,
            text=r.text,
        )
        for r in rows
    ]
    return doc, refs


def summarize_document(
    session: Session,
    document_id: str,
    owner_id: str,
    provider: LLMProvider | None = None,
    max_sentences: int = 8,
) -> dict:
    doc, refs = _load_refs(session, document_id, owner_id)
    if not refs:
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "method": "none",
            "summary": "",
            "sentences": [],
            "notes": ["document has no indexed chunks"],
        }

    use_llm = provider is not None and not isinstance(provider, ExtractiveProvider)

    if not use_llm:
        embedder = get_embedder()
        picks = extractive_key_sentences(refs, embedder, max_sentences=max_sentences)
        sentences = [
            {
                "text": sent,
                "score": round(float(score), 4),
                "chunk_id": ref.chunk_id,
                "filename": ref.filename,
                "page_start": ref.page_start,
                "page_end": ref.page_end,
                "section": ref.section,
            }
            for score, ref, sent in picks
        ]
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "title": doc.title,
            "method": "extractive_centroid_mmr",
            "summary": " ".join(s["text"] for s in sentences),
            "sentences": sentences,
            "notes": [
                "extractive summary: sentences are quoted verbatim from the "
                "document; scores reflect centroid relevance (MMR-selected)"
            ],
        }

    # ---- LLM path: evidence blocks with citation validation -------------
    from ragdoc.retrieval.types import RetrievedChunk

    pseudo_chunks = [
        RetrievedChunk(
            chunk_id=r.chunk_id,
            document_id=doc.id,
            filename=r.filename,
            title=doc.title,
            text=r.text,
            chunk_index=i,
            page_start=r.page_start,
            page_end=r.page_end,
            section=r.section,
        )
        for i, r in enumerate(refs)
    ]
    blocks = build_evidence(pseudo_chunks, max_chars=get_settings().max_context_chars)
    user = (
        "Summarize the following document evidence in at most "
        f"{max_sentences} sentences.\n\nEvidence blocks:\n\n{render_evidence(blocks)}"
    )
    try:
        raw = provider.complete(SYSTEM_SUMMARY, user)
    except Exception as exc:  # noqa: BLE001
        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "method": "llm",
            "summary": "",
            "sentences": [],
            "notes": [f"LLM summarization failed: {exc}"],
        }

    by_key = {b.key: b for b in blocks}
    valid_keys = [k for k in dict.fromkeys(re.findall(r"\[(E\d+)\]", raw)) if k in by_key]
    citations = [
        {
            "key": k,
            "chunk_id": by_key[k].chunk.chunk_id,
            "filename": by_key[k].chunk.filename,
            "page_start": by_key[k].chunk.page_start,
            "page_end": by_key[k].chunk.page_end,
            "section": by_key[k].chunk.section,
        }
        for k in valid_keys
    ]
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "method": "llm",
        "summary": raw.strip(),
        "sentences": [],
        "citations": citations,
        "notes": ["generated by the configured LLM; citations validated against evidence"],
    }
