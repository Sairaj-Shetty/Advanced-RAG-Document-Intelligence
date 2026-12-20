"""Heuristic detection of conflicting statements across documents.

This module deliberately labels its output as *heuristic*: it aligns chunk and
sentence pairs across two documents and flags pairs that look semantically
similar while differing in numbers, dates or negation. Flags are candidate
conflicts for human review, not verified contradictions.
"""

from __future__ import annotations

import re
from itertools import islice

from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9']+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_NEGATIONS = {
    "not", "no", "never", "cannot", "can't", "won't", "doesn't", "don't", "didn't",
    "isn't", "aren't", "wasn't", "were", "without", "prohibited", "forbidden",
    "fail", "fails", "failed", "reject", "rejects", "must not", "shall not",
}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) >= 40]


def _has_negation(text: str) -> bool:
    low = text.lower()
    return any(neg in low for neg in _NEGATIONS)


def best_sentence_pairs(text_a: str, text_b: str, min_jaccard: float = 0.30) -> list[dict]:
    sents_a = _sentences(text_a)
    sents_b = _sentences(text_b)
    pairs: list[dict] = []
    for sa in sents_a:
        wa = _content_words(sa)
        best_sb, best_j = None, 0.0
        for sb in sents_b:
            j = _jaccard(wa, _content_words(sb))
            if j > best_j:
                best_sb, best_j = sb, j
        if best_sb is not None and best_j >= min_jaccard:
            pairs.append({"a": sa, "b": best_sb, "jaccard": round(best_j, 3)})
    pairs.sort(key=lambda p: -p["jaccard"])
    return pairs[:5]


def _side_field(side, name: str):  # type: ignore[no-untyped-def]
    """Read a field from either a TextRef dataclass or a legacy dict."""
    if isinstance(side, dict):
        return side.get(name)
    return getattr(side, name, None)


def _side_ref(side) -> dict:  # type: ignore[no-untyped-def]
    """Chunk reference dict for a TextRef (or a dict that already has one)."""
    if isinstance(side, dict):
        return side.get("ref") or {}
    return {
        "chunk_id": side.chunk_id,
        "page_start": side.page_start,
        "page_end": side.page_end,
        "section": side.section,
        "filename": side.filename,
    }


def find_conflicting_statements(
    aligned_pairs: list[dict], max_flags: int = 10
) -> list[dict]:
    """Inspect cross-document aligned chunk pairs for candidate conflicts.

    ``aligned_pairs`` items: ``{"a": TextRef, "b": TextRef, "similarity": float}``
    (see :mod:`ragdoc.analysis.compare`); dict sides with ``text``/``ref`` are
    also accepted for backward compatibility.
    """
    flags: list[dict] = []
    for pair in aligned_pairs:
        a, b = pair["a"], pair["b"]
        for sp in best_sentence_pairs(_side_field(a, "text"), _side_field(b, "text")):
            reason = None
            nums_a = set(_NUMBER_RE.findall(sp["a"]))
            nums_b = set(_NUMBER_RE.findall(sp["b"]))
            years_a = set(_YEAR_RE.findall(sp["a"]))
            years_b = set(_YEAR_RE.findall(sp["b"]))

            if years_a and years_b and years_a != years_b and sp["jaccard"] >= 0.4:
                reason = f"different years mentioned ({', '.join(sorted(years_a))} vs {', '.join(sorted(years_b))})"
            elif (
                nums_a
                and nums_b
                and nums_a != nums_b
                and sp["jaccard"] >= 0.4
                and not (nums_a & nums_b)
            ):
                reason = f"different numeric values ({', '.join(sorted(nums_a))} vs {', '.join(sorted(nums_b))})"
            elif sp["jaccard"] >= 0.45 and _has_negation(sp["a"]) != _has_negation(sp["b"]):
                reason = "opposite polarity (negation present on one side only)"

            if reason:
                flags.append(
                    {
                        "reason": reason,
                        "confidence": sp["jaccard"],
                        "a_excerpt": sp["a"],
                        "b_excerpt": sp["b"],
                        "a_ref": _side_ref(a),
                        "b_ref": _side_ref(b),
                        "chunk_similarity": round(pair["similarity"], 3),
                        "detection": "heuristic - candidate conflict, verify manually",
                    }
                )
                break  # one flag per chunk pair
        if len(flags) >= max_flags:
            break
    flags.sort(key=lambda f: -f["confidence"])
    return flags
