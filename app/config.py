"""Process settings loaded from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote


def _env_missing(environ: dict[str, str], key: str) -> bool:
    raw = environ.get(key)
    return raw is None or str(raw).strip() == ""


def apply_env_file(path: Path, environ: dict[str, str]) -> None:
    """Fill missing or empty keys from a .env file. OS values already set win."""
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
        if key and _env_missing(environ, key):
            environ[key] = value


def load_local_env() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    apply_env_file(env_path, os.environ)


def _read_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc
    if value < minimum:
        if minimum <= 0:
            raise RuntimeError(f"{name} must be zero or greater.")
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


def build_mongo_uri(
    raw_uri: str,
    user: str,
    password: str,
    auth_source: str,
) -> str:
    """Match backend Mongo config: URI plus optional user, password, and authSource."""
    cleaned_uri = (raw_uri or "").strip()
    cleaned_user = (user or "").strip()
    cleaned_auth = (auth_source or "").strip() or "admin"
    if not cleaned_uri or not cleaned_user or not password or "@" in cleaned_uri:
        return cleaned_uri

    if cleaned_uri.startswith("mongodb+srv://"):
        scheme = "mongodb+srv://"
    elif cleaned_uri.startswith("mongodb://"):
        scheme = "mongodb://"
    else:
        scheme = "mongodb://"
        cleaned_uri = scheme + cleaned_uri

    rest = cleaned_uri[len(scheme) :]
    host_and_path, separator, existing_query = rest.partition("?")
    first_slash = host_and_path.find("/")
    if first_slash == -1:
        host = host_and_path
        path = ""
    else:
        host = host_and_path[:first_slash]
        path = host_and_path[first_slash:]

    base = (
        f"{scheme}{quote(cleaned_user, safe='')}:"
        f"{quote(password, safe='')}@{host}{path}"
    )
    auth_query = f"authSource={quote(cleaned_auth, safe='')}"
    query = f"{existing_query}&{auth_query}" if separator else auth_query
    return f"{base}?{query}"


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
    batch_size: int
    language: str | None
    diarization_model: str
    hf_token: str
    api_key: str
    max_audio_bytes: int
    audio_download_timeout_seconds: float
    allow_private_audio_urls: bool
    allow_private_callback_urls: bool
    audio_storage: str
    audio_dir: str
    audio_s3_prefix: str
    aws_s3_bucket_name: str
    aws_s3_region: str
    aws_access_key_id: str
    aws_secret_access_key: str
    mongodb_uri: str
    mongodb_db_name: str
    mongodb_user: str
    mongodb_pass: str
    mongodb_auth_source: str
    server_id: str
    heartbeat_interval_seconds: int
    heartbeat_stale_seconds: int
    max_concurrent_transcriptions: int
    max_queued_jobs: int
    job_retention_hours: int
    host: str
    port: int


def load_settings() -> Settings:
    load_local_env()
    return Settings(
        whisper_model=os.environ.get("WHISPER_MODEL", "small").strip() or "small",
        device=os.environ.get("DEVICE", "cuda").strip() or "cuda",
        compute_type=os.environ.get("COMPUTE_TYPE", "float16").strip() or "float16",
        batch_size=_read_int("BATCH_SIZE", 4),
        language=_language(),
        diarization_model=os.environ.get(
            "DIARIZATION_MODEL",
            "pyannote/speaker-diarization-community-1",
        ).strip()
        or "pyannote/speaker-diarization-community-1",
        hf_token=os.environ.get("HF_TOKEN", "").strip(),
        api_key=os.environ.get("API_KEY", "").strip(),
        max_audio_bytes=_read_int("MAX_AUDIO_BYTES", 100 * 1024 * 1024),
        audio_download_timeout_seconds=_read_float(
            "AUDIO_DOWNLOAD_TIMEOUT_SECONDS",
            120,
        ),
        allow_private_audio_urls=_read_bool("ALLOW_PRIVATE_AUDIO_URLS", False),
        allow_private_callback_urls=_read_bool("ALLOW_PRIVATE_CALLBACK_URLS", False),
        audio_storage=os.environ.get("AUDIO_STORAGE", "local").strip().lower()
        or "local",
        audio_dir=os.environ.get("AUDIO_DIR", "").strip()
        or str(Path(__file__).resolve().parent.parent / "data" / "audio"),
        audio_s3_prefix=os.environ.get("AUDIO_S3_PREFIX", "transcriber/audio").strip()
        or "transcriber/audio",
        aws_s3_bucket_name=os.environ.get("AWS_S3_BUCKET_NAME", "").strip(),
        aws_s3_region=os.environ.get("AWS_S3_REGION", "us-west-1").strip()
        or "us-west-1",
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "").strip(),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "").strip(),
        mongodb_uri=build_mongo_uri(
            os.environ.get("MONGODB_URI", ""),
            os.environ.get("MONGODB_USER", ""),
            os.environ.get("MONGODB_PASS", ""),
            os.environ.get("MONGODB_AUTH_SOURCE", "admin"),
        ),
        mongodb_db_name=os.environ.get("MONGODB_DB_NAME", "transcriber").strip()
        or "transcriber",
        mongodb_user=os.environ.get("MONGODB_USER", "").strip(),
        mongodb_pass=os.environ.get("MONGODB_PASS", ""),
        mongodb_auth_source=os.environ.get("MONGODB_AUTH_SOURCE", "admin").strip()
        or "admin",
        server_id=os.environ.get("TRANSCRIBER_SERVER_ID", "").strip(),
        heartbeat_interval_seconds=_read_int("HEARTBEAT_INTERVAL_SECONDS", 10),
        heartbeat_stale_seconds=_read_int("HEARTBEAT_STALE_SECONDS", 30),
        max_concurrent_transcriptions=_read_int("MAX_CONCURRENT_TRANSCRIPTIONS", 1),
        max_queued_jobs=_read_int("MAX_QUEUED_JOBS", 100),
        job_retention_hours=_read_int("JOB_RETENTION_HOURS", 168, minimum=0),
        host=os.environ.get("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_read_int("PORT", 8000),
    )


settings = load_settings()
