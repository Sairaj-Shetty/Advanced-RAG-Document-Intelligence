"""Entity, date and number extraction.

Pattern-based extraction (deterministic, no external NER model). Every item
points back to the chunk it was found in. Heuristic candidates (name-like
capitalised sequences) are labelled separately from exact pattern matches,
and derived values (e.g. the overall date range) are reported under
``inferred``.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from datetime import datetime

from dateutil import parser as date_parser
from sqlalchemy import select
from sqlalchemy.orm import Session

from ragdoc.conversation.manager import NotFoundError
from ragdoc.db.models import Chunk, Document
from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)

ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
US_DATE = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{4})\b")
TEXT_DATE = re.compile(
    r"\b((?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:19|20)\d{2})\b"
)
YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
ACRONYM = re.compile(r"\b([A-Z]{2,10})s?\b")
NAME_SEQ = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b")
NUMBER_WITH_UNIT = re.compile(
    r"\b(\d+(?:\.\d+)?(?:\s*(?:%|percent|km|m|cm|mm|MB|GB|KB|ms|seconds?|minutes?|"
    r"hours?|days?|years?|months?|bytes?|bits?|octets?|Hz|kHz|MHz|GHz)))\b",
    re.IGNORECASE,
)

COMMON_WORDS = {
    "The", "This", "That", "These", "Those", "When", "Where", "What", "Which", "Who",
    "How", "A", "An", "In", "On", "For", "And", "But", "With", "From", "By", "As",
    "If", "It", "Its", "Each", "All", "Any", "Not", "No", "Yes", "January",
    "February", "March", "April", "June", "July", "August", "September", "October",
    "November", "December", "Page", "Section", "Figure", "Table", "Note", "See",
    "Must", "Shall", "May", "Can", "Will", "Section",
}


def _normalize_date(raw: str) -> str | None:
    try:
        dt = date_parser.parse(raw, fuzzy=False, default=datetime(2000, 1, 1))
        return dt.date().isoformat()
    except (ValueError, OverflowError, TypeError):
        return None


def extract_entities(
    session: Session,
    document_id: str,
    owner_id: str,
    max_items: int = 40,
) -> dict:
    doc = session.execute(
        select(Document).where(Document.id == document_id, Document.owner_id == owner_id)
    ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"document {document_id} not found")

    rows = session.execute(
        select(Chunk)
        .where(Chunk.document_id == document_id)
        .order_by(Chunk.chunk_index.asc())
        .limit(500)
    ).scalars().all()

    dates: dict[str, dict] = {}
    years: Counter = Counter()
    acronyms: Counter = Counter()
    units: Counter = Counter()
    names: Counter = Counter()
    name_sources: dict[str, dict] = {}

    for row in rows:
        text = row.text
        ref = {
            "chunk_id": row.id,
            "page_start": row.page_start,
            "page_end": row.page_end,
            "section": row.section,
        }
        for pattern in (ISO_DATE, US_DATE, TEXT_DATE):
            for m in pattern.finditer(text):
                raw = m.group(1)
                iso = _normalize_date(raw)
                if iso and iso not in dates:
                    line_start = text.rfind("\n", 0, m.start()) + 1
                    line_end = text.find("\n", m.end())
                    if line_end == -1:
                        line_end = len(text)
                    dates[iso] = {
                        "value": raw,
                        "iso": iso,
                        "excerpt": " ".join(text[line_start:line_end].split())[:300],
                        **ref,
                    }
        for m in YEAR.finditer(text):
            years[m.group(1)] += 1
        for m in ACRONYM.finditer(text):
            tok = m.group(1)
            if tok.upper() == tok and len(tok) >= 2:
                acronyms[tok] += 1
        for m in NUMBER_WITH_UNIT.finditer(text):
            units[m.group(1).lower()] += 1
        for m in NAME_SEQ.finditer(text):
            seq = m.group(1)
            first = seq.split()[0]
            if first in COMMON_WORDS or seq in COMMON_WORDS:
                continue
            names[seq] += 1
            name_sources.setdefault(seq, ref)

    sorted_dates = [dates[k] for k in sorted(dates)][:max_items]
    inferred: dict = {}
    if sorted_dates:
        inferred["date_range"] = {
            "earliest": sorted_dates[0]["iso"],
            "latest": sorted_dates[-1]["iso"],
            "note": "derived from the dates found in the document (inferred)",
        }

    return {
        "document_id": doc.id,
        "filename": doc.filename,
        "title": doc.title,
        "extracted": {
            "dates": sorted_dates,
            "years": [{"year": y, "count": c} for y, c in years.most_common(15)],
            "acronyms": [
                {"acronym": a, "count": c} for a, c in acronyms.most_common(max_items)
            ],
            "quantities": [
                {"value": v, "count": c} for v, c in units.most_common(15)
            ],
            "name_candidates": [
                {"name": n, "count": c, "source": name_sources.get(n)}
                for n, c in names.most_common(max_items)
                if c >= 2
            ],
        },
        "inferred": inferred,
        "notes": [
            "dates/years/acronyms/quantities are exact pattern matches (extracted); "
            "name_candidates are heuristic capitalised sequences; date_range is derived",
        ],
    }
