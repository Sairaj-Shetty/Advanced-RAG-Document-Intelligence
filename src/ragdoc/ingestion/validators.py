"""File validation for uploaded documents."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field

ALLOWED_EXTENSIONS = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "txt": "text/plain",
    "csv": "text/csv",
}

MAX_TEXT_PROBE_BYTES = 4 * 1024 * 1024


class ValidationError(ValueError):
    """Raised when an upload fails validation."""


@dataclass
class ValidationResult:
    doc_type: str
    content_type: str
    warnings: list[str] = field(default_factory=list)


def _check_pdf(head: bytes) -> None:
    if not head.startswith(b"%PDF-"):
        raise ValidationError("File does not start with a %PDF- header.")


def _check_docx(head: bytes, filename: str) -> None:
    if not head.startswith(b"PK"):
        raise ValidationError("DOCX file must be a ZIP-based Office Open XML document.")
    # Deeper check is done by the extractor (needs the full buffer); here we
    # only guard against plain zip files that are not Word documents.
    if head[:4] not in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        raise ValidationError("DOCX file has an invalid ZIP header.")


def _check_text(head: bytes) -> None:
    if b"\x00" in head:
        raise ValidationError("Text file contains NUL bytes; binary files are not accepted as .txt/.csv.")
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            head.decode(enc)
            return
        except UnicodeDecodeError:
            continue
    raise ValidationError("Text file could not be decoded as UTF-8/UTF-16/Latin-1.")


def validate_upload(filename: str, data: bytes, max_bytes: int) -> ValidationResult:
    """Validate extension, magic bytes and size. Raises ValidationError."""
    if not filename or not filename.strip():
        raise ValidationError("Filename is required.")
    if len(filename) > 512:
        raise ValidationError("Filename is too long (max 512 characters).")
    if not data:
        raise ValidationError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise ValidationError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")

    lower = filename.lower()
    ext = lower.rsplit(".", 1)[-1] if "." in lower else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '.{ext}'. Allowed types: {sorted(ALLOWED_EXTENSIONS)}."
        )

    content_type = ALLOWED_EXTENSIONS[ext]
    head = data[:MAX_TEXT_PROBE_BYTES]
    warnings: list[str] = []

    if ext == "pdf":
        _check_pdf(head)
    elif ext == "docx":
        _check_docx(head, filename)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if "word/document.xml" not in names:
                    raise ValidationError("ZIP archive does not contain word/document.xml (not a DOCX).")
        except zipfile.BadZipFile as exc:
            raise ValidationError(f"Invalid DOCX (bad ZIP): {exc}") from exc
    else:  # txt / csv
        _check_text(head)
        if ext == "csv" and len(data) > 0 and data.count(b"\n") < 1:
            warnings.append("CSV file has no line breaks; it may not be a delimited text file.")

    return ValidationResult(doc_type=ext, content_type=content_type, warnings=warnings)
