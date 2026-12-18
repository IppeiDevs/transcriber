"""Process settings loaded from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def apply_env_file(path: Path, environ: dict[str, str]) -> None:
    """Copy KEY=VALUE lines into environ without overriding keys already set."""
    if not path.is_file():
        return

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()

        key, separator, value = line.partition("=")
        if not separator:
            continue

        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key and key not in environ:
            environ[key] = value


def load_local_env() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    apply_env_file(env_path, os.environ)


def _read_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def _read_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number.") from exc
    if value <= 0:
        raise RuntimeError(f"{name} must be greater than zero.")
    return value


def _read_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _language() -> str | None:
    raw = os.environ.get("LANGUAGE", "en")
    cleaned = raw.strip()
    if cleaned.lower() in {"", "auto", "none"}:
        return None
    return cleaned


@dataclass(frozen=True)
class Settings:
    whisper_model: str
    device: str
    compute_type: str
    cpu_threads: int
    batch_size: int
    language: str | None
    diarization_model: str
    hf_token: str
    api_key: str
    summary_base_url: str
    summary_api_key: str
    summary_model: str
    summary_timeout_seconds: float
    summary_input_chars: int
    ollama_base_url: str
    ollama_model: str
    ollama_timeout_seconds: float
    max_audio_bytes: int
    audio_download_timeout_seconds: float
    allow_private_audio_urls: bool
    host: str
    port: int


def load_settings() -> Settings:
    load_local_env()
    return Settings(
        whisper_model=os.environ.get("WHISPER_MODEL", "small").strip() or "small",
        device=os.environ.get("DEVICE", "cpu").strip() or "cpu",
        compute_type=os.environ.get("COMPUTE_TYPE", "float32").strip() or "float32",
        cpu_threads=_read_int("CPU_THREADS", 8),
        batch_size=_read_int("BATCH_SIZE", 4),
        language=_language(),
        diarization_model=os.environ.get(
            "DIARIZATION_MODEL",
            "pyannote/speaker-diarization-community-1",
        ).strip()
        or "pyannote/speaker-diarization-community-1",
        hf_token=os.environ.get("HF_TOKEN", "").strip(),
        api_key=os.environ.get("API_KEY", "").strip(),
        summary_base_url=os.environ.get(
            "SUMMARY_BASE_URL",
            "https://api.openai.com/v1",
        ).strip()
        or "https://api.openai.com/v1",
        summary_api_key=os.environ.get("SUMMARY_API_KEY", "").strip(),
        summary_model=os.environ.get("SUMMARY_MODEL", "gpt-4o-mini").strip()
        or "gpt-4o-mini",
        summary_timeout_seconds=_read_float("SUMMARY_TIMEOUT_SECONDS", 60),
        summary_input_chars=_read_int("SUMMARY_INPUT_CHARS", 48_000),
        ollama_base_url=os.environ.get(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        ).strip()
        or "http://127.0.0.1:11434",
        ollama_model=os.environ.get("OLLAMA_MODEL", "qwen3:4b").strip() or "qwen3:4b",
        ollama_timeout_seconds=_read_float("OLLAMA_TIMEOUT_SECONDS", 120),
        max_audio_bytes=_read_int("MAX_AUDIO_BYTES", 100 * 1024 * 1024),
        audio_download_timeout_seconds=_read_float(
            "AUDIO_DOWNLOAD_TIMEOUT_SECONDS",
            120,
        ),
        allow_private_audio_urls=_read_bool("ALLOW_PRIVATE_AUDIO_URLS", False),
        host=os.environ.get("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_read_int("PORT", 8000),
    )


settings = load_settings()
