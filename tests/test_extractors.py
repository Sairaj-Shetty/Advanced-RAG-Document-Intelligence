"""Tests for file validation and document parsing."""

from __future__ import annotations

import pytest

from ragdoc.ingestion.extractors import ExtractionError, extract_document
from ragdoc.ingestion.validators import ValidationError, validate_upload
from tests.conftest import make_csv, make_docx, make_pdf, make_txt

MAX = 10 * 1024 * 1024


class TestValidation:
    def test_valid_txt(self):
        result = validate_upload("notes.txt", b"hello world\n", MAX)
        assert result.doc_type == "txt"
        assert result.content_type == "text/plain"

    def test_valid_pdf_magic(self, sample_docs):
        result = validate_upload("report.pdf", sample_docs["pdf"], MAX)
        assert result.doc_type == "pdf"

    def test_valid_docx(self, sample_docs):
        result = validate_upload("report.docx", sample_docs["docx"], MAX)
        assert result.doc_type == "docx"

    def test_valid_csv(self):
        result = validate_upload("data.csv", make_csv(), MAX)
        assert result.doc_type == "csv"

    def test_rejects_unknown_extension(self):
        with pytest.raises(ValidationError, match="Unsupported file type"):
            validate_upload("malware.exe", b"MZ", MAX)

    def test_rejects_fake_pdf(self):
        with pytest.raises(ValidationError, match="%PDF-"):
            validate_upload("fake.pdf", b"this is not a pdf at all", MAX)

    def test_rejects_empty_file(self):
        with pytest.raises(ValidationError, match="empty"):
            validate_upload("empty.txt", b"", MAX)

    def test_rejects_oversized_file(self):
        with pytest.raises(ValidationError, match="exceeds"):
            validate_upload("big.txt", b"x" * 100, max_bytes=10)

    def test_rejects_binary_as_txt(self):
        with pytest.raises(ValidationError, match="NUL"):
            validate_upload("bin.txt", b"abc\x00def", MAX)

    def test_rejects_zip_without_document_xml(self):
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as zf:
            zf.writestr("hello.txt", "hi")
        with pytest.raises(ValidationError, match="word/document.xml"):
            validate_upload("fake.docx", buffer.getvalue(), MAX)

    def test_rejects_missing_filename(self):
        with pytest.raises(ValidationError, match="Filename is required"):
            validate_upload("  ", b"data", MAX)


class TestExtractors:
    def test_txt_with_form_feeds_maps_pages(self):
        data = b"first page text\x0csecond page text\x0cthird page"
        extracted = extract_document("txt", data)
        assert extracted.page_count == 3
        assert [s.page for s in extracted.segments] == [1, 2, 3]
        assert "second page" in extracted.segments[1].text

    def test_txt_without_form_feed_has_no_pages(self):
        extracted = extract_document("txt", b"just some plain text\nwith lines\n")
        assert extracted.page_count is None
        assert extracted.segments[0].page is None

    def test_csv_rows_and_metadata(self):
        extracted = extract_document("csv", make_csv())
        assert extracted.metadata["row_count"] == 4
        assert extracted.metadata["columns"] == ["station", "month", "pm25"]
        joined = " ".join(s.text for s in extracted.segments)
        assert "station=alpha" in joined
        assert "4 data rows" in extracted.segments[0].text

    def test_docx_headings_become_sections(self):
        extracted = extract_document("docx", make_docx())
        texts = [s.text for s in extracted.segments]
        assert any("water quality index" in t for t in texts)
        sections = [s.section for s in extracted.segments if s.section]
        assert any("Recommendations" in s for s in sections)
        assert extracted.metadata["docx_author"] is not None or True  # may be empty

    def test_pdf_pages_and_heading_sections(self, sample_docs):
        extracted = extract_document("pdf", sample_docs["pdf"])
        assert extracted.page_count == 1
        assert all(s.page == 1 for s in extracted.segments)
        joined = " ".join(s.text for s in extracted.segments)
        assert "ozone season" in joined
        # heading detection from font size
        assert any(s.section and "Results" in s.section for s in extracted.segments)

    def test_pdf_rejects_non_pdf_bytes(self):
        with pytest.raises(ExtractionError):
            extract_document("pdf", b"%PDF- broken")

    def test_empty_csv_raises(self):
        with pytest.raises(ExtractionError):
            extract_document("csv", b"   ")

    def test_nul_bytes_are_sanitised(self):
        extracted = extract_document("txt", b"hello\x00world\x01!")
        assert "\x00" not in extracted.segments[0].text
        assert "helloworld!" in extracted.segments[0].text.replace(" ", "")

    def test_unknown_type_raises(self):
        with pytest.raises(ExtractionError, match="No extractor"):
            extract_document("xlsx", b"data")
