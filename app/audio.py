"""Save an upload, or download a recording URL, to a temp file."""

from __future__ import annotations

import logging
import os
import tempfile
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import UploadFile

from app.media import (
    AudioFetchError,
    AudioInputError,
    filename_from_url,
    suffix_for_audio,
    validate_audio_url,
)

logger = logging.getLogger(__name__)

REDIRECTS = {301, 302, 303, 307, 308}
MAX_REDIRECTS = 3


async def write_upload(upload: UploadFile, max_bytes: int) -> tuple[str, str]:
    filename = os.path.basename(upload.filename or "") or "recording.wav"
    suffix = suffix_for_audio(filename, upload.content_type)
    path = _temp_path(suffix)
    total = 0

    try:
        with open(path, "wb") as handle:
            while chunk := await upload.read(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise AudioInputError("Audio file is too large.")
                handle.write(chunk)
        if total == 0:
            raise AudioInputError("Uploaded file is empty.")
    except Exception:
        _remove(path)
        raise

    return path, filename


async def download_audio(
    url: str,
    *,
    username: str | None,
    password: str | None,
    max_bytes: int,
    timeout_seconds: float,
    allow_private: bool,
) -> tuple[str, str]:
    current = validate_audio_url(url, allow_private=allow_private)
    original_host = (urlparse(current).hostname or "").lower()
    timeout = httpx.Timeout(timeout_seconds)

    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            host = (urlparse(current).hostname or "").lower()
            auth = None
            if username and host == original_host:
                auth = httpx.BasicAuth(username, password or "")

            try:
                async with client.stream("GET", current, auth=auth) as response:
                    if response.status_code in REDIRECTS:
                        location = response.headers.get("location")
                        if not location:
                            raise AudioFetchError(
                                "Audio URL redirect is missing a location."
                            )
                        current = validate_audio_url(
                            urljoin(current, location),
                            allow_private=allow_private,
                        )
                        continue

                    if response.status_code >= 400:
                        raise AudioFetchError(
                            f"Audio URL returned HTTP {response.status_code}."
                        )

                    return await _write_response(response, current, max_bytes)
            except httpx.HTTPError as exc:
                logger.warning("Audio download failed for host %s", host)
                raise AudioFetchError("The recording could not be downloaded.") from exc

    raise AudioFetchError("Audio URL redirected too many times.")


async def _write_response(
    response: httpx.Response,
    url: str,
    max_bytes: int,
) -> tuple[str, str]:
    length = response.headers.get("content-length")
    if length:
        try:
            if int(length) > max_bytes:
                raise AudioInputError("Audio file is too large.")
        except ValueError:
            pass

    filename = filename_from_url(url)
    path = _temp_path(suffix_for_audio(filename, response.headers.get("content-type")))
    total = 0

    try:
        with open(path, "wb") as handle:
            async for chunk in response.aiter_bytes(1024 * 1024):
                total += len(chunk)
                if total > max_bytes:
                    raise AudioInputError("Audio file is too large.")
                handle.write(chunk)
        if total == 0:
            raise AudioInputError("Audio URL returned an empty file.")
    except Exception:
        _remove(path)
        raise

    return path, filename


def _temp_path(suffix: str) -> str:
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    path = handle.name
    handle.close()
    return path


def _remove(path: str) -> None:
    if path and os.path.exists(path):
        os.remove(path)
