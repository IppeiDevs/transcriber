"""Checks and names for uploaded or downloaded recordings."""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

CONTENT_SUFFIX = {
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "video/mp4": ".mp4",
    "audio/ogg": ".ogg",
    "audio/webm": ".webm",
    "video/webm": ".webm",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
}
ALLOWED_SUFFIXES = set(CONTENT_SUFFIX.values()) | {".mpeg", ".mpga"}


class AudioInputError(ValueError):
    """The caller sent a recording this service will not accept."""


class AudioFetchError(Exception):
    """The recording URL could not be downloaded."""


def ip_is_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _ips_for_host(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise AudioInputError("Audio URL host could not be resolved.") from exc

    ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for info in infos:
        address = info[4][0]
        try:
            ips.append(ipaddress.ip_address(address))
        except ValueError:
            continue
    if not ips:
        raise AudioInputError("Audio URL host could not be resolved.")
    return ips


def validate_audio_url(
    url: str,
    *,
    resolve: bool = True,
    allow_private: bool = False,
) -> str:
    return validate_public_http_url(
        url,
        kind="Audio URL",
        resolve=resolve,
        allow_private=allow_private,
        credential_detail=(
            "Remove credentials from the audio URL and send them as form fields."
        ),
    )


def validate_callback_url(
    url: str,
    *,
    resolve: bool = True,
    allow_private: bool = False,
) -> str:
    return validate_public_http_url(
        url,
        kind="Callback URL",
        resolve=resolve,
        allow_private=allow_private,
        credential_detail="Remove credentials from the callback URL.",
    )


def validate_public_http_url(
    url: str,
    *,
    kind: str,
    resolve: bool = True,
    allow_private: bool = False,
    credential_detail: str,
) -> str:
    if not isinstance(url, str) or not url.strip():
        raise AudioInputError(f"{kind} is required.")

    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise AudioInputError(f"{kind} must start with http:// or https://.")
    if parsed.username or parsed.password:
        raise AudioInputError(credential_detail)

    host = parsed.hostname
    if not host:
        raise AudioInputError(f"{kind} is missing a host.")

    lowered = host.lower()
    blocked_name = (
        lowered == "localhost"
        or lowered.endswith(".local")
        or lowered.endswith(".internal")
    )
    if blocked_name and not allow_private:
        raise AudioInputError(f"{kind} host is not allowed.")

    if blocked_name and allow_private:
        return cleaned

    if not resolve and not _is_ip(host):
        return cleaned

    try:
        ips = _ips_for_host(host)
    except AudioInputError as exc:
        raise AudioInputError(f"{kind} host could not be resolved.") from exc
    if not allow_private and any(ip_is_blocked(ip) for ip in ips):
        raise AudioInputError(f"{kind} host is not allowed.")
    return cleaned


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


def filename_from_url(url: str) -> str:
    name = os.path.basename(urlparse(url).path)
    if not name or name in {".", "/"}:
        return "recording.wav"
    return name[:200]


def suffix_for_audio(filename: str, content_type: str | None) -> str:
    if content_type:
        media_type = content_type.split(";", 1)[0].strip().lower()
        mapped = CONTENT_SUFFIX.get(media_type)
        if mapped:
            return mapped

    suffix = os.path.splitext(filename)[1].lower()
    if suffix in ALLOWED_SUFFIXES:
        return suffix
    return ".wav"
