"""Main Streamlit entry point for the StudyMate AI application (Phase 2)."""

from typing import Any

import httpx
import streamlit as st

from backend.config import settings
from frontend.dashboard import render_document_upload


def fetch_backend_health(api_base_url: str, timeout: float = 5.0) -> tuple[dict[str, Any] | None, str | None]:
    """Call the FastAPI GET /health endpoint and return (payload, error_message)."""
    health_url = f"{api_base_url.rstrip('/')}/health"
    try:
        response = httpx.get(health_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            return None, "Backend returned an unexpected response format."
        return payload, None
    except httpx.ConnectError:
        return None, f"Could not connect to backend at {health_url}. Make sure FastAPI is running."
    except httpx.TimeoutException:
        return None, f"Request to {health_url} timed out after {timeout:.1f}s."
    except httpx.HTTPStatusError as exc:
        return None, f"Backend returned HTTP {exc.response.status_code} from {health_url}."
    except ValueError:
        return None, f"Backend returned invalid JSON from {health_url}."
    except httpx.HTTPError as exc:
        return None, f"HTTP error while contacting backend: {exc}"


def render_sidebar() -> bool:
    """Render sidebar configuration details and return True if refresh was clicked."""
    with st.sidebar:
        st.header("Configuration")
        st.write(f"**Environment:** `{settings.app_env}`")
        st.write(f"**Active Provider:** `{settings.active_provider}`")
        st.write(f"**Backend URL:** `{settings.api_base_url}`")
        st.divider()
        return st.button("Refresh Health Status", use_container_width=True)


def render_health_section(health: dict[str, Any] | None, error: str | None) -> None:
    """Render backend API and LLM provider readiness status."""
    st.subheader("System Status")

    if error:
        st.error(error)
        st.info("Start the backend server with `uvicorn backend.main:app --reload`.")
        return

    if not health:
        st.warning("No health data available.")
        return

    provider = health.get("provider", {})
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Backend API", str(health.get("status", "unknown")).upper())
    with col2:
        st.metric("LLM Provider", str(provider.get("active_provider", "unknown")).upper())
    with col3:
        configured = bool(provider.get("configured", False))
        st.metric("Provider Ready", "Yes" if configured else "No")

    if not provider.get("configured", False):
        missing: list[str] = []
        if not provider.get("api_key_set", False):
            missing.append("`GROQ_API_KEY`")
        if not provider.get("model_set", False):
            missing.append("`GROQ_MODEL`")
        missing_text = " and ".join(missing) if missing else "provider settings"
        st.warning(f"Update your `.env` file with {missing_text} to complete Groq configuration.")
    else:
        st.success(f"Groq provider configured with model `{provider.get('model')}`.")


def main() -> None:
    """Render the StudyMate AI Phase 1 Streamlit application."""
    st.set_page_config(
        page_title=settings.app_name,
        page_icon="📚",
        layout="wide",
    )

    render_sidebar()

    st.title(f"📚 {settings.app_name}")
    st.caption(
        "Phase 2 — Configuration, FastAPI health check, PDF upload, and text extraction."
    )
    st.divider()

    health, error = fetch_backend_health(settings.api_base_url)
    render_health_section(health, error)

    st.divider()
    render_document_upload(settings.api_base_url)

    st.divider()
    st.subheader("Upcoming Phases")
    st.write(
        "Embeddings, vector databases, RAG retrieval, chatbot Q&A, study aids, and quizzes "
        "will be implemented in subsequent phases."
    )


if __name__ == "__main__":
    main()
