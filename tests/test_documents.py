"""Unit and API tests for PDF validation, storage, and text extraction."""

from dataclasses import replace
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from fastapi.testclient import TestClient
import pytest

from backend import document_processor, main


def _make_pdf_bytes(page_texts: list[str], password: str | None = None) -> bytes:
    """Create an in-memory PDF containing the provided page texts."""
    doc = fitz.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)

        if password:
            return doc.tobytes(
                encryption=fitz.PDF_ENCRYPT_AES_256,
                owner_pw=password,
                user_pw=password,
            )
        return doc.tobytes()
    finally:
        doc.close()


def _make_zero_page_pdf_bytes() -> bytes:
    """Create a minimal valid PDF structure with zero pages."""
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj\n"
        b"xref\n"
        b"0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"trailer << /Size 3 /Root 1 0 R >>\n"
        b"startxref\n"
        b"115\n"
        b"%%EOF\n"
    )


def test_extract_multipage_pdf_preserves_page_numbers(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes(["Introduction to StudyMate", "Chapter 1: Foundations"])

    result = document_processor.process_uploaded_pdf(
        filename="notes.pdf",
        file_bytes=pdf_bytes,
        content_type="application/pdf",
        upload_dir=tmp_path,
    )

    assert result.filename == "notes.pdf"
    assert result.total_pages == 2
    assert result.extraction_status == "success"
    assert len(result.document_id) == 32
    assert result.saved_path.exists()
    assert result.saved_path.parent == tmp_path.resolve()
    assert result.pages[0].page_number == 1
    assert "Introduction to StudyMate" in result.pages[0].text
    assert result.pages[1].page_number == 2
    assert "Chapter 1: Foundations" in result.pages[1].text
    assert "--- Page 1 ---" in result.extracted_text
    assert "--- Page 2 ---" in result.extracted_text


def test_pdf_with_no_extractable_text_returns_no_text_status(tmp_path: Path) -> None:
    pdf_bytes = _make_pdf_bytes(["", "   "])

    result = document_processor.process_uploaded_pdf(
        filename="blank.pdf",
        file_bytes=pdf_bytes,
        content_type="application/pdf",
        upload_dir=tmp_path,
    )

    assert result.total_pages == 2
    assert result.extraction_status == "no_text"
    assert result.extracted_text == ""
    assert [p.page_number for p in result.pages] == [1, 2]
    assert all(p.text == "" for p in result.pages)
    assert result.saved_path.exists()


def test_empty_file_raises_empty_document_error(tmp_path: Path) -> None:
    with pytest.raises(document_processor.EmptyDocumentError):
        document_processor.process_uploaded_pdf(
            filename="empty.pdf",
            file_bytes=b"",
            content_type="application/pdf",
            upload_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_zero_page_pdf_raises_empty_document_error(tmp_path: Path) -> None:
    zero_page_bytes = _make_zero_page_pdf_bytes()
    with pytest.raises(document_processor.EmptyDocumentError):
        document_processor.process_uploaded_pdf(
            filename="zero_pages.pdf",
            file_bytes=zero_page_bytes,
            content_type="application/pdf",
            upload_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_password_protected_pdf_raises_error(tmp_path: Path) -> None:
    protected_bytes = _make_pdf_bytes(["Secret study notes"], password="secret")

    with pytest.raises(document_processor.PasswordProtectedPDFError):
        document_processor.process_uploaded_pdf(
            filename="locked.pdf",
            file_bytes=protected_bytes,
            content_type="application/pdf",
            upload_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_corrupted_pdf_raises_error(tmp_path: Path) -> None:
    with pytest.raises(document_processor.CorruptedPDFError):
        document_processor.process_uploaded_pdf(
            filename="broken.pdf",
            file_bytes=b"%PDF-1.4\nthis is not valid pdf content!!!",
            content_type="application/pdf",
            upload_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_non_pdf_magic_bytes_raises_corrupted_error(tmp_path: Path) -> None:
    with pytest.raises(document_processor.CorruptedPDFError):
        document_processor.process_uploaded_pdf(
            filename="fake.pdf",
            file_bytes=b"plain text pretending to be a pdf",
            content_type="application/pdf",
            upload_dir=tmp_path,
        )


def test_unsupported_file_type_raises_error(tmp_path: Path) -> None:
    with pytest.raises(document_processor.UnsupportedFileTypeError):
        document_processor.process_uploaded_pdf(
            filename="notes.txt",
            file_bytes=b"hello world",
            content_type="text/plain",
            upload_dir=tmp_path,
        )


def test_file_exceeding_max_size_raises_error() -> None:
    oversized = b"%PDF-" + b"0" * document_processor.MAX_UPLOAD_SIZE_BYTES
    with pytest.raises(document_processor.FileTooLargeError):
        document_processor.validate_file_size(oversized)


def test_sanitize_filename_strips_traversal_path() -> None:
    assert document_processor.sanitize_filename("../../evil/notes.pdf") == "notes.pdf"
    assert document_processor.sanitize_filename(r"C:\temp\lecture.pdf") == "lecture.pdf"


def test_upload_endpoint_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    test_settings = replace(main.settings, upload_dir=tmp_path)
    monkeypatch.setattr(main, "settings", test_settings)

    client = TestClient(main.app)
    pdf_bytes = _make_pdf_bytes(["Hello Page 1", "Hello Page 2"])

    response = client.post(
        "/documents/upload",
        files={"file": ("lecture.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["filename"] == "lecture.pdf"
    assert payload["total_pages"] == 2
    assert payload["extraction_status"] == "success"
    assert "--- Page 1 ---" in payload["extracted_text"]
    assert "--- Page 2 ---" in payload["extracted_text"]
    assert (tmp_path / f"{payload['document_id']}.pdf").exists()


def test_upload_endpoint_rejects_invalid_extension(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "settings", replace(main.settings, upload_dir=tmp_path))
    client = TestClient(main.app)

    response = client.post(
        "/documents/upload",
        files={"file": ("notes.docx", b"not a pdf", "application/octet-stream")},
    )

    assert response.status_code == 415
    assert "detail" in response.json()
    assert list(tmp_path.iterdir()) == []


def test_upload_endpoint_rejects_password_protected_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "settings", replace(main.settings, upload_dir=tmp_path))
    client = TestClient(main.app)

    protected = _make_pdf_bytes(["Top secret"], password="pass")
    response = client.post(
        "/documents/upload",
        files={"file": ("secret.pdf", protected, "application/pdf")},
    )

    assert response.status_code == 400
    assert "password-protected" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_endpoint_rejects_oversized_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "settings", replace(main.settings, upload_dir=tmp_path))
    monkeypatch.setattr(main, "MAX_UPLOAD_SIZE_BYTES", 1024)
    client = TestClient(main.app)

    response = client.post(
        "/documents/upload",
        files={"file": ("huge.pdf", b"%PDF-" + b"a" * 2048, "application/pdf")},
    )

    assert response.status_code == 413
    assert "maximum allowed limit" in response.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_upload_endpoint_returns_no_text_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "settings", replace(main.settings, upload_dir=tmp_path))
    client = TestClient(main.app)

    blank_pdf = _make_pdf_bytes([""])
    response = client.post(
        "/documents/upload",
        files={"file": ("scan.pdf", blank_pdf, "application/pdf")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_pages"] == 1
    assert payload["extraction_status"] == "no_text"
    assert payload["extracted_text"] == ""
