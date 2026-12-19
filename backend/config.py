"""Application configuration and environment variable management."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_PATH: Path = (BASE_DIR / ".env").resolve()


class ConfigurationError(ValueError):
    """Raised when application configuration values are missing or invalid."""


def _parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse a string environment variable into a boolean."""
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_port(value: str | None, default: int = 8000) -> int:
    """Parse and validate a TCP port number from an environment variable."""
    if value is None or not value.strip():
        return default
    try:
        port = int(value.strip())
    except ValueError as exc:
        raise ConfigurationError(f"Invalid BACKEND_PORT value: {value!r}") from exc
    if not 1 <= port <= 65535:
        raise ConfigurationError(f"BACKEND_PORT must be between 1 and 65535, got {port}.")
    return port


def _resolve_path(raw_path: str | None, default_relative: str) -> Path:
    """Resolve a configured path relative to the project root when not absolute."""
    candidate = Path(raw_path.strip()) if raw_path and raw_path.strip() else Path(default_relative)
    return candidate if candidate.is_absolute() else BASE_DIR / candidate


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    app_name: str = "StudyMate AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = True

    active_provider: str = "groq"
    groq_api_key: str = ""
    groq_model: str = ""

    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    upload_dir: Path = BASE_DIR / "data" / "uploads"
    vector_db_path: Path = BASE_DIR / "data" / "vector_db"

    @property
    def is_groq_configured(self) -> bool:
        """Return True when both Groq API key and model name are configured."""
        return bool(self.groq_api_key.strip() and self.groq_model.strip())

    def get_provider_summary(self) -> dict[str, Any]:
        """Return non-sensitive metadata describing the active LLM provider."""
        provider = self.active_provider.lower()
        api_key_set = bool(self.groq_api_key.strip()) if provider == "groq" else False
        model_set = bool(self.groq_model.strip()) if provider == "groq" else False
        model_name = self.groq_model.strip() if provider == "groq" and model_set else None

        return {
            "active_provider": provider,
            "configured": api_key_set and model_set,
            "api_key_set": api_key_set,
            "model_set": model_set,
            "model": model_name,
        }


def _load_env_file(env_path: Path = ENV_PATH) -> bool:
    """Load environment variables from the resolved project-root .env file."""
    if not env_path.is_file():
        return False
    return load_dotenv(dotenv_path=env_path, override=False)


def load_settings() -> Settings:
    """Load application settings from the project .env file and environment."""
    _load_env_file(ENV_PATH)

    backend_host = os.getenv("BACKEND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    backend_port = _parse_port(os.getenv("BACKEND_PORT"), default=8000)
    default_api_url = f"http://{backend_host}:{backend_port}"

    return Settings(
        app_env=os.getenv("APP_ENV", "development").strip() or "development",
        debug=_parse_bool(os.getenv("DEBUG"), default=True),
        active_provider=os.getenv("ACTIVE_PROVIDER", "groq").strip().lower() or "groq",
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", "").strip(),
        backend_host=backend_host,
        backend_port=backend_port,
        api_base_url=os.getenv("API_BASE_URL", default_api_url).strip().rstrip("/") or default_api_url,
        upload_dir=_resolve_path(os.getenv("UPLOAD_DIR"), "data/uploads"),
        vector_db_path=_resolve_path(os.getenv("VECTOR_DB_PATH"), "data/vector_db"),
    )


settings: Settings = load_settings()
