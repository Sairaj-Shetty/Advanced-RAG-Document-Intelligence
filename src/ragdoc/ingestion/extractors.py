"""Text extraction for supported document types.

Each extractor returns an :class:`ExtractedDocument` made of ordered
:class:`Segment` objects. Segments carry page numbers whenever the source
format provides them (PDF pages, form-feed delimited plain text) plus a
running section heading when one could be detected.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from statistics import median

from ragdoc.logging_conf import get_logger

logger = get_logger(__name__)


class ExtractionError(RuntimeError):
    """Raised when a document cannot be parsed."""


@dataclass
class Segment:
    text: str
    page: int | None = None
    section: str | None = None


@dataclass
class ExtractedDocument:
    segments: list[Segment]
    page_count: int | None = None
    title: str | None = None
    language: str | None = None
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------
_NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+)*)[.\s]\s*\S")
_MD_HEADING = re.compile(r"^#{1,6}\s+\S")


def _pdf_heading_level(text: str, size: float, body_size: float) -> int | None:
    """Conservative heading detection from typography."""
    text = text.strip()
    if not (3 <= len(text) <= 120):
        return None
    if text.endswith((".", ",", ";", ":") ) and not _NUMBERED_HEADING.match(text):
        return None
    numbered = _NUMBERED_HEADING.match(text)
    big = size >= body_size * 1.12
    if not (numbered or big):
        return None
    if text.islower():
        return None
    if numbered:
        return text.split()[0].count(".") + 1
    return 1


def extract_pdf(data: bytes) -> ExtractedDocument:
    try:
        import pymupdf
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError("pymupdf is required for PDF extraction") from exc

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"Could not open PDF: {exc}") from exc

    with doc:
        meta = doc.metadata or {}
        page_count = doc.page_count
        segments: list[Segment] = []
        warnings: list[str] = []
        heading_stack: list[str] = []

        for page_index in range(page_count):
            page = doc.load_page(page_index)
            page_dict = page.get_text("dict")
            blocks = page_dict.get("blocks", [])

            # Estimate body font size for this page.
            sizes: list[float] = []
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            sizes.append(float(span.get("size", 0)))
            body_size = median(sizes) if sizes else 10.0

            for block in blocks:
                if block.get("type") != 0:
                    continue  # skip images
                lines_out: list[str] = []
                block_heading_level: int | None = None
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(span.get("text", "") for span in spans).rstrip()
                    if not line_text.strip():
                        lines_out.append("")
                        continue
                    dominant = max(spans, key=lambda s: len(s.get("text", "")), default={})
                    size = float(dominant.get("size", body_size))
                    level = _pdf_heading_level(line_text, size, body_size)
                    if level is not None and len(line_text.strip()) <= 100:
                        block_heading_level = level
                    lines_out.append(line_text)
                text = "\n".join(lines_out).strip()
                if not text:
                    continue

                if block_heading_level is not None:
                    depth = block_heading_level - 1
                    heading_stack = heading_stack[:depth]
                    heading_stack.append(text.replace("\n", " ")[:200])
                    section = " > ".join(heading_stack)
                    segments.append(Segment(text=text, page=page_index + 1, section=section))
                else:
                    section = " > ".join(heading_stack) if heading_stack else None
                    segments.append(Segment(text=text, page=page_index + 1, section=section))

        title = (meta.get("title") or "").strip() or None
        if title and len(title) > 1024:
            title = title[:1024]
        if page_count == 0:
            warnings.append("PDF contains no pages.")
        if not segments:
            warnings.append("No extractable text found (scanned/image-only PDF?).")

        return ExtractedDocument(
            segments=segments,
            page_count=page_count,
            title=title,
            language=None,
            metadata={
                "pdf_author": (meta.get("author") or "").strip() or None,
                "pdf_creator": (meta.get("creator") or "").strip() or None,
                "pdf_producer": (meta.get("producer") or "").strip() or None,
                "pdf_creation_date": (meta.get("creationDate") or "").strip() or None,
            },
            warnings=warnings,
        )


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------
def extract_docx(data: bytes) -> ExtractedDocument:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError("python-docx is required for DOCX extraction") from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise ExtractionError(f"Could not open DOCX: {exc}") from exc

    segments: list[Segment] = []
    heading_stack: list[str] = []
    warnings: list[str] = []

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style is not None else "") or ""
        style_l = style.lower()
        if style_l.startswith("heading") or style_l == "title":
            try:
                level = int(re.sub(r"\D", "", style) or 1)
            except ValueError:
                level = 1
            if style_l == "title":
                level = 0
            heading_stack = heading_stack[:level]
            heading_stack.append(text[:200])
            segments.append(Segment(text=text, page=None, section=" > ".join(heading_stack)))
        else:
            section = " > ".join(heading_stack) if heading_stack else None
            segments.append(Segment(text=text, page=None, section=section))

    # Tables -> pipe-delimited text so their content is retrievable too.
    for table in document.tables:
        rows: list[str] = []
        for row in table.rows[:500]:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            rows.append(" | ".join(cells))
        if rows:
            table_text = "\n".join(rows)
            section = " > ".join(heading_stack) if heading_stack else None
            segments.append(Segment(text=table_text, page=None, section=section))

    core = document.core_properties
    if len(segments) == 0:
        warnings.append("DOCX contains no paragraphs with text.")

    return ExtractedDocument(
        segments=segments,
        page_count=None,
        title=(core.title or "").strip() or None,
        language=None,
        metadata={
            "docx_author": (core.author or "").strip() or None,
            "docx_created": core.created.isoformat() if core.created else None,
            "docx_modified": core.modified.isoformat() if core.modified else None,
            "docx_revision": core.revision,
            "paragraph_count": len(document.paragraphs),
            "table_count": len(document.tables),
        },
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# TXT (with form-feed page mapping)
# --------------------------------------------------------------------------
def _decode_text(data: bytes) -> tuple[str, str, list[str]]:
    warnings: list[str] = []
    for enc in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            if enc not in ("utf-8-sig", "utf-8"):
                warnings.append(f"Decoded text using fallback encoding {enc}.")
            return text, enc, warnings
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ExtractionError("Could not decode text file with any known encoding.")


def extract_txt(data: bytes) -> ExtractedDocument:
    text, encoding, warnings = _decode_text(data)
    pages = text.split("\f") if "\f" in text else [text]
    segments: list[Segment] = []
    for idx, page_text in enumerate(pages, start=1):
        page_text = page_text.strip("\r\n")
        if not page_text.strip() and len(pages) > 1:
            continue
        segments.append(
            Segment(text=page_text, page=idx if len(pages) > 1 else None, section=None)
        )
    return ExtractedDocument(
        segments=segments,
        page_count=len(pages) if len(pages) > 1 else None,
        title=None,
        language=None,
        metadata={"encoding": encoding, "line_count": text.count("\n") + 1},
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# CSV
# --------------------------------------------------------------------------
def extract_csv(data: bytes) -> ExtractedDocument:
    import csv as csvmod

    text, encoding, warnings = _decode_text(data)
    if not text.strip():
        raise ExtractionError("CSV file is empty.")

    try:
        dialect = csvmod.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csvmod.Error:
        dialect = None
        delimiter = ","

    reader = csvmod.reader(io.StringIO(text), dialect=dialect)
    try:
        rows = list(reader)
    except csvmod.Error as exc:
        raise ExtractionError(f"Could not parse CSV: {exc}") from exc

    if not rows:
        raise ExtractionError("CSV file contains no rows.")

    header = [h.strip() for h in rows[0]]
    data_rows = rows[1:]
    if any(h == "" for h in header):
        header = [f"column_{i + 1}" for i in range(len(header))]

    segments: list[Segment] = []
    segments.append(
        Segment(
            text=(
                f"CSV dataset with {len(data_rows)} data rows and {len(header)} columns. "
                f"Columns: {', '.join(header)}."
            ),
            page=None,
            section="Dataset overview",
        )
    )

    # Batch rows into segments of ~1500 chars so downstream chunking stays
    # granular even for very wide tables.
    batch_lines: list[str] = []
    batch_start = 1
    batch_chars = 0
    row_no = 0
    for i, row in enumerate(data_rows, start=1):
        row_no = i
        pairs = []
        for col, val in zip(header, row):
            if val != "":
                pairs.append(f"{col}={val}")
        line = f"row {i}: " + "; ".join(pairs)
        if batch_lines and batch_chars + len(line) > 1500:
            segments.append(
                Segment(
                    text="\n".join(batch_lines),
                    page=None,
                    section=f"Rows {batch_start}-{i - 1}",
                )
            )
            batch_lines, batch_chars, batch_start = [], 0, i
        batch_lines.append(line)
        batch_chars += len(line) + 1
    if batch_lines:
        segments.append(
            Segment(
                text="\n".join(batch_lines),
                page=None,
                section=f"Rows {batch_start}-{row_no}",
            )
        )

    return ExtractedDocument(
        segments=segments,
        page_count=None,
        title=None,
        language=None,
        metadata={
            "encoding": encoding,
            "delimiter": delimiter,
            "columns": header,
            "row_count": len(data_rows),
        },
        warnings=warnings,
    )


# --------------------------------------------------------------------------
EXTRACTORS = {
    "pdf": extract_pdf,
    "docx": extract_docx,
    "txt": extract_txt,
    "csv": extract_csv,
}


def _sanitize_segments(result: ExtractedDocument) -> None:
    """Strip NUL bytes and other C0 control chars (except \\n/\\r\\t) that
    PostgreSQL text columns reject and PDFs occasionally contain."""
    cleaned: list[Segment] = []
    for seg in result.segments:
        text = seg.text.replace("\x00", "")
        text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", "", text)
        if text != seg.text:
            cleaned.append(Segment(text=text, page=seg.page, section=seg.section))
        else:
            cleaned.append(seg)
    result.segments = cleaned


def extract_document(doc_type: str, data: bytes) -> ExtractedDocument:
    fn = EXTRACTORS.get(doc_type)
    if fn is None:
        raise ExtractionError(f"No extractor for document type '{doc_type}'.")
    result = fn(data)
    if not result.segments:
        raise ExtractionError("Document produced no extractable text.")
    _sanitize_segments(result)
    if not any(s.text.strip() for s in result.segments):
        raise ExtractionError("Document produced no usable text after sanitisation.")
    return result
