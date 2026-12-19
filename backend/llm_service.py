"""LLM provider setup and client factory for StudyMate AI.

Phase 1 configures Groq as the initial provider without implementing
chat completion or RAG workflows.
"""

from typing import Any

from backend.config import Settings, settings as default_settings

SUPPORTED_PROVIDERS: tuple[str, ...] = ("groq",)


class LLMConfigurationError(RuntimeError):
    """Raised when the active LLM provider is unsupported or misconfigured."""


def get_active_provider(cfg: Settings | None = None) -> str:
    """Return and validate the configured LLM provider name."""
    active_cfg = cfg or default_settings
    provider = active_cfg.active_provider.strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        supported = ", ".join(SUPPORTED_PROVIDERS)
        raise LLMConfigurationError(
            f"Unsupported ACTIVE_PROVIDER {provider!r}. Supported providers: {supported}."
        )
    return provider


def get_provider_status(cfg: Settings | None = None) -> dict[str, Any]:
    """Return non-sensitive readiness information for the active LLM provider."""
    active_cfg = cfg or default_settings
    summary = active_cfg.get_provider_summary()
    provider = summary["active_provider"]
    summary["supported"] = provider in SUPPORTED_PROVIDERS
    return summary


def get_groq_client(cfg: Settings | None = None) -> Any:
    """Create and return a configured Groq client instance.

    Raises:
        LLMConfigurationError: If the active provider is not Groq, required
            environment variables are missing, or the `groq` SDK is unavailable.
    """
    active_cfg = cfg or default_settings
    provider = get_active_provider(active_cfg)
    if provider != "groq":
        raise LLMConfigurationError(f"Expected ACTIVE_PROVIDER='groq', got {provider!r}.")

    if not active_cfg.groq_api_key:
        raise LLMConfigurationError(
            "GROQ_API_KEY is not set. Add it to your .env file before initializing the Groq client."
        )

    if not active_cfg.groq_model:
        raise LLMConfigurationError(
            "GROQ_MODEL is not set. Add a valid Groq model name to your .env file."
        )

    try:
        from groq import Groq
    except ImportError as exc:
        raise LLMConfigurationError(
            "The 'groq' package is not installed. Run 'pip install -r requirements.txt'."
        ) from exc

    return Groq(api_key=active_cfg.groq_api_key)
