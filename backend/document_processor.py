"""Document validation, storage, and page-by-page PDF text extraction."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - fallback for older PyMuPDF releases
    import fitz  # type: ignore[no-redef]

from backend.config import settings

MAX_UPLOAD_SIZE_BYTES: int = 20 * 1024 * 1024  # 20 MB
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf"})
ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"application/pdf", "application/x-pdf", "application/octet-stream"}
)
PDF_MAGIC_BYTES: bytes = b"%PDF-"


class DocumentProcessingError(Exception):
    """Base exception for document validation, storage, and extraction errors."""

    status_code: int = 400


class UnsupportedFileTypeError(DocumentProcessingError):
    """Raised when an uploaded file is not a supported PDF document."""

    status_code = 415


class FileTooLargeError(DocumentProcessingError):
    """Raised when an uploaded file exceeds the maximum allowed size."""

    status_code = 413


class EmptyDocumentError(DocumentProcessingError):
    """Raised when an uploaded file or PDF has zero bytes or zero pages."""

    status_code = 400


class PasswordProtectedPDFError(DocumentProcessingError):
    """Raised when a PDF is encrypted and requires a password to read."""

    status_code = 400


class CorruptedPDFError(DocumentProcessingError):
    """Raised when a PDF cannot be parsed due to corruption or invalid structure."""

    status_code = 400


class DocumentStorageError(DocumentProcessingError):
    """Raised when saving an uploaded PDF to disk fails."""

    status_code = 500


@dataclass(frozen=True)
class PageText:
    """Extracted text content for a single PDF page."""

    page_number: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize page text to a JSON-compatible dictionary."""
        return {
            "page_number": self.page_number,
            "text": self.text,
        }


@dataclass(frozen=True)
class ExtractedDocument:
    """Structured result returned after validating, extracting, and storing a PDF."""

    document_id: str
    filename: str
    total_pages: int
    extracted_text: str
    pages: list[PageText]
    extraction_status: str
    saved_path: Path

    def to_dict(self) -> dict[str, Any]:
        """Serialize extraction metadata and content (excluding internal file path)."""
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "total_pages": self.total_pages,
            "extracted_text": self.extracted_text,
            "pages": [page.to_dict() for page in self.pages],
            "extraction_status": self.extraction_status,
        }


def sanitize_filename(filename: str | None) -> str:
    """Return a safe base filename stripped of any directory traversal components."""
    raw = (filename or "").strip()
    if not raw:
        raise UnsupportedFileTypeError("Uploaded file must have a valid .pdf filename.")
    # Normalize Windows and POSIX path separators before extracting the basename.
    cleaned = Path(raw.replace("\\", "/")).name
    if not cleaned:
        raise UnsupportedFileTypeError("Uploaded file must have a valid .pdf filename.")
    return cleaned


def validate_file_type(filename: str, content_type: str | None = None) -> None:
    """Validate that the uploaded file has a .pdf extension and compatible MIME type."""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'unknown'}'. Only PDF (.pdf) files are supported."
        )

    if content_type:
        normalized_mime = content_type.split(";", 1)[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_CONTENT_TYPES:
            raise UnsupportedFileTypeError(
                f"Unsupported content type '{normalized_mime}'. Expected 'application/pdf'."
            )


def validate_file_size(file_bytes: bytes, max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES) -> None:
    """Validate that uploaded content is non-empty and within the size limit."""
    size = len(file_bytes)
    if size == 0:
        raise EmptyDocumentError("Uploaded PDF file is empty (0 bytes).")
    if size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileTooLargeError(
            f"File size exceeds the maximum allowed limit of {max_mb:.0f} MB."
        )


def _format_page_numbered_text(pages: list[PageText]) -> str:
    """Combine non-empty extracted pages into a single string with page markers."""
    sections = [
        f"--- Page {page.page_number} ---\n{page.text}"
        for page in pages
        if page.text
    ]
    return "\n\n".join(sections)


def extract_text_from_pdf_bytes(file_bytes: bytes) -> tuple[int, list[PageText], str, str]:
    """Extract text page-by-page from PDF bytes using PyMuPDF.

    Returns:
        Tuple of (total_pages, pages, combined_text, extraction_status).
    """
    validate_file_size(file_bytes)

    if not file_bytes.lstrip().startswith(PDF_MAGIC_BYTES):
        raise CorruptedPDFError("File content is not a valid PDF document.")

    doc = None
    try:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except (fitz.FileDataError, RuntimeError, ValueError) as exc:
            raise CorruptedPDFError("PDF file is corrupted or unreadable.") from exc

        if doc.needs_pass:
            raise PasswordProtectedPDFError(
                "PDF is password-protected. Please upload an unlocked PDF."
            )

        total_pages = int(doc.page_count)
        if total_pages == 0:
            raise EmptyDocumentError("PDF contains no pages.")

        pages: list[PageText] = []
        has_text = False
        for page_index in range(total_pages):
            try:
                page = doc.load_page(page_index)
                raw_text = page.get_text("text") or ""
            except Exception as exc:
                raise CorruptedPDFError(
                    f"Failed to read page {page_index + 1} due to PDF corruption."
                ) from exc

            cleaned_text = raw_text.strip()
            if cleaned_text:
                has_text = True
            pages.append(PageText(page_number=page_index + 1, text=cleaned_text))

        combined_text = _format_page_numbered_text(pages)
        extraction_status = "success" if has_text else "no_text"
        return total_pages, pages, combined_text, extraction_status
    finally:
        if doc is not None:
            doc.close()


def save_uploaded_pdf(
    file_bytes: bytes,
    document_id: str,
    upload_dir: Path | None = None,
) -> Path:
    """Persist validated PDF bytes to the uploads directory."""
    target_dir = (upload_dir or settings.upload_dir).resolve()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        destination = (target_dir / f"{document_id}.pdf").resolve()
        if destination.parent != target_dir:
            raise DocumentStorageError("Invalid destination path for uploaded document.")
        destination.write_bytes(file_bytes)
        return destination
    except DocumentStorageError:
        raise
    except OSError as exc:
        raise DocumentStorageError(f"Failed to save uploaded PDF: {exc}") from exc


def process_uploaded_pdf(
    filename: str | None,
    file_bytes: bytes,
    content_type: str | None = None,
    upload_dir: Path | None = None,
) -> ExtractedDocument:
    """Validate, extract text from, and save an uploaded PDF document."""
    safe_name = sanitize_filename(filename)
    validate_file_type(safe_name, content_type=content_type)

    total_pages, pages, combined_text, extraction_status = extract_text_from_pdf_bytes(
        file_bytes
    )

    document_id = uuid4().hex
    saved_path = save_uploaded_pdf(
        file_bytes=file_bytes,
        document_id=document_id,
        upload_dir=upload_dir,
    )

    return ExtractedDocument(
        document_id=document_id,
        filename=safe_name,
        total_pages=total_pages,
        extracted_text=combined_text,
        pages=pages,
        extraction_status=extraction_status,
        saved_path=saved_path,
    )
