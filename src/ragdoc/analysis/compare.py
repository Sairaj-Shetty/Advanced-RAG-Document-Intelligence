"""Cross-document comparison: shared topics, distinctive key points, conflicts.

Everything reported as *extracted* is quoted from the documents; everything
reported as *inferred* is computed by the system (embedding alignment or
heuristics) and is labelled as such in the response.
"""

from __future__ import annotations

import re

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.analysis.conflicts import find_conflicting_statements
from ragdoc.analysis.summarize import TextRef, extractive_key_sentences
from ragdoc.conversation.manager import NotFoundError
from ragdoc.db.models import Chunk, Document
from ragdoc.embeddings import get_embedder
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9']+")


def _load(session: Session, document_id: str, owner_id: str, cap: int = 400) -> tuple[Document, list[TextRef]]:
    doc = session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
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


def _ref_dict(ref: TextRef) -> dict:
    return {
        "chunk_id": ref.chunk_id,
        "filename": ref.filename,
        "page_start": ref.page_start,
        "page_end": ref.page_end,
        "section": ref.section,
    }


def _first_sentence(text: str, limit: int = 360) -> str:
    for part in re.split(r"(?<=[.!?])\s+|\n+", text):
        part = " ".join(part.split())
        if len(part) >= 40:
            return part[:limit] + (" …" if len(part) > limit else "")
    return " ".join(text.split())[:limit]


def _doc_stats(doc: Document, refs: list[TextRef]) -> dict:
    pages = [r.page_start for r in refs if r.page_start is not None]
    sections = {r.section for r in refs if r.section}
    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "byte_size": doc.byte_size,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "pages_cited_range": [min(pages), max(pages)] if pages else None,
        "distinct_sections": len(sections),
    }


def compare_documents(
    session: Session,
    document_a: str,
    document_b: str,
    owner_id: str,
    max_points: int = 6,
) -> dict:
    if document_a == document_b:
        raise ValueError("Pick two different documents to compare.")

    doc_a, refs_a = _load(session, document_a, owner_id)
    doc_b, refs_b = _load(session, document_b, owner_id)
    if not refs_a or not refs_b:
        raise ValueError("Both documents must be indexed before comparison.")

    embedder = get_embedder()
    vec_a = embedder.embed([r.text for r in refs_a])
    vec_b = embedder.embed([r.text for r in refs_b])
    sims = vec_a @ vec_b.T  # cosine (vectors are normalised)

    # ---- alignment (inferred): greedy best matches above threshold ------
    aligned: list[dict] = []
    used_b: set[int] = set()
    order = sorted(range(len(refs_a)), key=lambda i: -float(sims[i].max()))
    for i in order:
        j = int(np.argmax(sims[i]))
        sim = float(sims[i, j])
        if sim < 0.55 or j in used_b:
            continue
        used_b.add(j)
        aligned.append({"a": refs_a[i], "b": refs_b[j], "similarity": sim})
        if len(aligned) >= 12:
            break

    shared_topics = [
        {
            "topic_excerpt_a": _first_sentence(p["a"].text),
            "topic_excerpt_b": _first_sentence(p["b"].text),
            "similarity": round(p["similarity"], 3),
            "a_ref": _ref_dict(p["a"]),
            "b_ref": _ref_dict(p["b"]),
        }
        for p in aligned[:8]
    ]

    # ---- distinctive key points per document (extracted) ---------------
    key_a = extractive_key_sentences(refs_a, embedder, max_sentences=max_points)
    key_b = extractive_key_sentences(refs_b, embedder, max_sentences=max_points)

    def _points(picks) -> list[dict]:  # type: ignore[no-untyped-def]
        return [
            {
                "text": sent,
                "chunk_id": ref.chunk_id,
                "filename": ref.filename,
                "page_start": ref.page_start,
                "page_end": ref.page_end,
                "section": ref.section,
            }
            for _, ref, sent in picks
        ]

    # ---- lexical overlap (inferred) ------------------------------------
    words_a = set()
    words_b = set()
    for r in refs_a:
        words_a.update(_WORD_RE.findall(r.text.lower()))
    for r in refs_b:
        words_b.update(_WORD_RE.findall(r.text.lower()))
    union = words_a | words_b
    jaccard = len(words_a & words_b) / len(union) if union else 0.0

    conflicts = find_conflicting_statements(aligned)

    return {
        "document_a": _doc_stats(doc_a, refs_a),
        "document_b": _doc_stats(doc_b, refs_b),
        "shared_topics": shared_topics,
        "key_points_a": _points(key_a),
        "key_points_b": _points(key_b),
        "potential_conflicts": conflicts,
        "inferred": {
            "vocabulary_jaccard": round(jaccard, 3),
            "aligned_chunk_pairs": len(aligned),
            "mean_alignment_similarity": (
                round(float(np.mean([p["similarity"] for p in aligned])), 3) if aligned else 0.0
            ),
            "note": (
                "shared_topics and vocabulary overlap are embedding/lexical alignments "
                "(inferred), key points are verbatim extracted sentences, "
                "potential_conflicts are heuristic candidates for manual review"
            ),
        },
    }
