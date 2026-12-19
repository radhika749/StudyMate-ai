"""Reusable Streamlit UI components and layout helpers."""

from typing import Any

import streamlit as st


def render_extraction_result(result: dict[str, Any]) -> None:
    """Display PDF extraction metadata, full text, and page-by-page content."""
    extraction_status = str(result.get("extraction_status", "unknown"))
    total_pages = int(result.get("total_pages", 0))
    filename = str(result.get("filename", "Unknown"))
    document_id = str(result.get("document_id", "N/A"))
    extracted_text = str(result.get("extracted_text", ""))
    pages = result.get("pages", [])

    if extraction_status == "success":
        st.success(f"Successfully extracted text from **{filename}**.")
    elif extraction_status == "no_text":
        st.warning(
            f"**{filename}** was uploaded, but no extractable text was found "
            "(it may be blank or a scanned image-only PDF)."
        )
    else:
        st.info(f"Extraction finished with status: `{extraction_status}`.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Pages", total_pages)
    with col2:
        st.metric("Extraction Status", extraction_status)
    with col3:
        st.metric("Characters Extracted", len(extracted_text))

    st.caption(f"**Document ID:** `{document_id}`  |  **Filename:** `{filename}`")

    if extracted_text:
        st.text_area(
            "Extracted Text (with page numbers)",
            value=extracted_text,
            height=300,
            disabled=False,
        )

    if isinstance(pages, list) and pages:
        with st.expander("View Page-by-Page Output", expanded=False):
            for page in pages:
                page_number = page.get("page_number", "?")
                page_text = str(page.get("text", "")).strip()
                st.markdown(f"**Page {page_number}**")
                if page_text:
                    st.text(page_text)
                else:
                    st.caption("_No extractable text on this page._")
                st.divider()
