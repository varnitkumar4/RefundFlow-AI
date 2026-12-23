from dataclasses import dataclass
import os


def _read_float_env(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def _read_int_env(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class UIConfig:
    """Environment-driven configuration for the Streamlit frontend (never embeds secrets)."""

    api_base_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: float = 30.0
    max_evidence_file_bytes: int = 5 * 1024 * 1024
    allowed_evidence_extensions: tuple[str, ...] = (
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".pdf",
    )

    @classmethod
    def from_env(cls) -> "UIConfig":
        raw_url = (os.getenv("VIRA_API_BASE_URL") or "http://127.0.0.1:8000").strip()
        cleaned_url = raw_url.rstrip("/") or "http://127.0.0.1:8000"
        return cls(
            api_base_url=cleaned_url,
            api_timeout_seconds=_read_float_env("VIRA_API_TIMEOUT_SECONDS", 30.0),
            max_evidence_file_bytes=_read_int_env(
                "VIRA_EVIDENCE_MAX_FILE_BYTES", 5 * 1024 * 1024
            ),
        )
