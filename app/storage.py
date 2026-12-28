"""Store queued recordings on local disk or in S3 until transcription finishes."""

from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
from pathlib import Path

from app.config import Settings
from app.jobs import remove_file

logger = logging.getLogger(__name__)
BYTES_PER_GB = 1024 ** 3


def bytes_to_gb(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / BYTES_PER_GB, 2)


class AudioStorage:
    def save(self, filename: str, source_path: str) -> str:
        raise NotImplementedError

    def exists(self, audio_id: str | None) -> bool:
        raise NotImplementedError

    def prepare(self, audio_id: str | None, filename: str) -> tuple[str, bool]:
        """Return a local path WhisperX can read, and whether that path is a temp copy."""
        raise NotImplementedError

    def delete(self, audio_id: str | None) -> None:
        raise NotImplementedError

    def usage(self) -> dict:
        raise NotImplementedError


def disk_usage(path: str | Path) -> dict:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target)
    total_bytes = int(usage.total)
    used_bytes = int(usage.used)
    available_bytes = int(usage.free)
    return {
        "path": str(target),
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "available_bytes": available_bytes,
        "total_gb": bytes_to_gb(total_bytes),
        "used_gb": bytes_to_gb(used_bytes),
        "available_gb": bytes_to_gb(available_bytes),
    }


def queued_files_usage(directory: Path) -> tuple[int, int]:
    files = 0
    total = 0
    if not directory.is_dir():
        return files, total
    for entry in directory.iterdir():
        if not entry.is_file():
            continue
        files += 1
        total += entry.stat().st_size
    return files, total


def audio_suffix(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix and len(suffix) <= 8 and suffix[1:].replace("_", "").isalnum():
        return suffix
    return ".wav"


def new_audio_id(filename: str) -> str:
    return uuid.uuid4().hex + audio_suffix(filename)


class LocalAudioStorage(AudioStorage):
    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, audio_id: str) -> Path:
        safe_name = Path(audio_id).name
        if safe_name != audio_id or not safe_name:
            raise RuntimeError("The recording for this job is missing.")
        return self.directory / safe_name

    def save(self, filename: str, source_path: str) -> str:
        audio_id = new_audio_id(filename)
        destination = self._path(audio_id)
        shutil.copy2(source_path, destination)
        if destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
            raise RuntimeError("The recording for this job is missing.")
        return audio_id

    def exists(self, audio_id: str | None) -> bool:
        if not audio_id:
            return False
        try:
            path = self._path(audio_id)
        except RuntimeError:
            return False
        return path.is_file() and path.stat().st_size > 0

    def prepare(self, audio_id: str | None, filename: str) -> tuple[str, bool]:
        if not self.exists(audio_id):
            raise RuntimeError("The recording for this job is missing.")
        return str(self._path(audio_id or "")), False

    def delete(self, audio_id: str | None) -> None:
        if not audio_id:
            return
        try:
            self._path(audio_id).unlink(missing_ok=True)
        except RuntimeError:
            logger.warning("Skipped deleting an invalid audio id")

    def usage(self) -> dict:
        queued_files, queued_bytes = queued_files_usage(self.directory)
        disk = disk_usage(self.directory)
        return {
            "backend": "local",
            "available_bytes": disk["available_bytes"],
            "available_gb": disk["available_gb"],
            "total_bytes": disk["total_bytes"],
            "total_gb": disk["total_gb"],
            "used_bytes": disk["used_bytes"],
            "used_gb": disk["used_gb"],
            "queued_audio_bytes": queued_bytes,
            "queued_audio_gb": bytes_to_gb(queued_bytes),
            "queued_audio_files": queued_files,
            "disk": disk,
        }


class S3AudioStorage(AudioStorage):
    def __init__(
        self,
        *,
        bucket: str,
        region: str,
        prefix: str,
        access_key: str,
        secret_key: str,
    ):
        import boto3

        self.bucket = bucket
        self.region = region
        self.prefix = prefix.strip().strip("/")
        client_kwargs: dict[str, str] = {}
        if region:
            client_kwargs["region_name"] = region
        if access_key and secret_key:
            client_kwargs["aws_access_key_id"] = access_key
            client_kwargs["aws_secret_access_key"] = secret_key
        self.client = boto3.client("s3", **client_kwargs)

    def _key(self, audio_id: str) -> str:
        safe_name = Path(audio_id).name
        if safe_name != audio_id or not safe_name:
            raise RuntimeError("The recording for this job is missing.")
        if self.prefix:
            return f"{self.prefix}/{safe_name}"
        return safe_name

    def save(self, filename: str, source_path: str) -> str:
        audio_id = new_audio_id(filename)
        self.client.upload_file(source_path, self.bucket, self._key(audio_id))
        return audio_id

    def exists(self, audio_id: str | None) -> bool:
        if not audio_id:
            return False
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(audio_id))
        except Exception:
            return False
        return True

    def prepare(self, audio_id: str | None, filename: str) -> tuple[str, bool]:
        if not audio_id or not self.exists(audio_id):
            raise RuntimeError("The recording for this job is missing.")
        suffix = audio_suffix(filename or audio_id)
        handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        path = handle.name
        handle.close()
        try:
            self.client.download_file(self.bucket, self._key(audio_id), path)
        except Exception:
            remove_file(path)
            raise
        if Path(path).stat().st_size == 0:
            remove_file(path)
            raise RuntimeError("The recording for this job is missing.")
        return path, True

    def delete(self, audio_id: str | None) -> None:
        if not audio_id:
            return
        try:
            self.client.delete_object(Bucket=self.bucket, Key=self._key(audio_id))
        except Exception:
            logger.exception("Could not delete stored audio %s", audio_id)

    def usage(self) -> dict:
        disk = disk_usage(tempfile.gettempdir())
        queued_files = None
        queued_bytes = None
        try:
            queued_files, queued_bytes = self._queued_usage()
        except Exception:
            logger.exception("Could not list queued audio in S3")
        return {
            "backend": "s3",
            "available_bytes": disk["available_bytes"],
            "available_gb": disk["available_gb"],
            "total_bytes": disk["total_bytes"],
            "total_gb": disk["total_gb"],
            "used_bytes": disk["used_bytes"],
            "used_gb": disk["used_gb"],
            "queued_audio_bytes": queued_bytes,
            "queued_audio_gb": bytes_to_gb(queued_bytes),
            "queued_audio_files": queued_files,
            "bucket": self.bucket,
            "prefix": self.prefix,
            "disk": disk,
        }

    def _queued_usage(self) -> tuple[int, int]:
        files = 0
        total = 0
        kwargs: dict[str, str] = {"Bucket": self.bucket}
        if self.prefix:
            kwargs["Prefix"] = f"{self.prefix}/"
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(**kwargs):
            for item in page.get("Contents") or []:
                files += 1
                total += int(item.get("Size") or 0)
        return files, total


def build_audio_storage(settings: Settings) -> AudioStorage:
    mode = (settings.audio_storage or "local").strip().lower()
    if mode == "s3":
        if not settings.aws_s3_bucket_name:
            raise RuntimeError("AWS_S3_BUCKET_NAME is required when AUDIO_STORAGE=s3.")
        logger.info("Queued audio is stored in S3 bucket %s", settings.aws_s3_bucket_name)
        return S3AudioStorage(
            bucket=settings.aws_s3_bucket_name,
            region=settings.aws_s3_region,
            prefix=settings.audio_s3_prefix,
            access_key=settings.aws_access_key_id,
            secret_key=settings.aws_secret_access_key,
        )
    if mode != "local":
        raise RuntimeError("AUDIO_STORAGE must be local or s3.")
    logger.info("Queued audio is stored on disk at %s", settings.audio_dir)
    return LocalAudioStorage(settings.audio_dir)
