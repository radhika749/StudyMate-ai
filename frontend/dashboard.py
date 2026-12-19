"""Dashboard view for uploading PDF documents and inspecting extracted text."""

from typing import Any

import httpx
import streamlit as st

from frontend import components

MAX_UPLOAD_SIZE_MB = 20
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024


def upload_pdf_to_backend(
    api_base_url: str,
    filename: str,
    file_bytes: bytes,
    content_type: str = "application/pdf",
    timeout: float = 30.0,
) -> tuple[dict[str, Any] | None, str | None]:
    """Upload a PDF to POST /documents/upload and return (payload, error_message)."""
    upload_url = f"{api_base_url.rstrip('/')}/documents/upload"
    files = {"file": (filename, file_bytes, content_type)}

    try:
        response = httpx.post(upload_url, files=files, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return None, "Backend returned an unexpected response format."
        return payload, None
    except httpx.ConnectError:
        return None, f"Could not connect to backend at {upload_url}. Make sure FastAPI is running."
    except httpx.TimeoutException:
        return None, f"Upload request to {upload_url} timed out after {timeout:.1f}s."
    except httpx.HTTPStatusError as exc:
        detail = f"Backend returned HTTP {exc.response.status_code}."
        try:
            error_body = exc.response.json()
            if isinstance(error_body, dict) and error_body.get("detail"):
                detail = str(error_body["detail"])
        except ValueError:
            pass
        return None, detail
    except ValueError:
        return None, f"Backend returned invalid JSON from {upload_url}."
    except httpx.HTTPError as exc:
        return None, f"HTTP error while uploading document: {exc}"


def render_document_upload(api_base_url: str) -> None:
    """Render the PDF upload control and display extracted document results."""
    st.subheader("Upload Study Document (PDF)")
    st.caption(f"Supported format: PDF only. Maximum file size: {MAX_UPLOAD_SIZE_MB} MB.")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        accept_multiple_files=False,
        help=f"Upload a text-based PDF (up to {MAX_UPLOAD_SIZE_MB} MB) to extract text page by page.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_size_mb = len(file_bytes) / (1024 * 1024)
        st.write(f"Selected: **{uploaded_file.name}** ({file_size_mb:.2f} MB)")

        if len(file_bytes) > MAX_UPLOAD_SIZE_BYTES:
            st.error(
                f"File exceeds the maximum allowed limit of {MAX_UPLOAD_SIZE_MB} MB."
            )
        elif st.button("Upload & Extract Text", type="primary"):
            with st.spinner("Uploading and extracting text..."):
                result, error = upload_pdf_to_backend(
                    api_base_url=api_base_url,
                    filename=uploaded_file.name,
                    file_bytes=file_bytes,
                    content_type=uploaded_file.type or "application/pdf",
                )

            if error:
                st.session_state.pop("last_extraction", None)
                st.error(error)
            elif result is not None:
                st.session_state["last_extraction"] = result

    last_extraction = st.session_state.get("last_extraction")
    if isinstance(last_extraction, dict):
        st.divider()
        st.subheader("Extraction Results")
        components.render_extraction_result(last_extraction)
