"""Turn diarized segments into the transcript returned by the API."""

from __future__ import annotations


def segments_from_result(result: dict) -> list[dict]:
    segments: list[dict] = []
    for segment in result.get("segments") or []:
        if not isinstance(segment, dict):
            continue
        try:
            start = float(segment["start"])
            end = float(segment["end"])
        except (KeyError, TypeError, ValueError):
            continue
        segments.append(
            {
                "start": round(start, 3),
                "end": round(end, 3),
                "text": str(segment.get("text") or "").strip(),
                "speaker": str(segment.get("speaker") or "UNKNOWN"),
            }
        )
    return segments


def render_transcript(segments: list[dict]) -> str:
    lines: list[str] = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        speaker = str(segment.get("speaker") or "UNKNOWN")
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def render_paragraphs(segments: list[dict]) -> str:
    """One line per speaker turn. Consecutive lines from the same speaker are joined."""
    turns: list[tuple[str, list[str]]] = []
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        speaker = str(segment.get("speaker") or "UNKNOWN")
        if turns and turns[-1][0] == speaker:
            turns[-1][1].append(text)
        else:
            turns.append((speaker, [text]))
    return "\n".join(f"{speaker}: {' '.join(parts)}" for speaker, parts in turns)


def job_result_payload(
    *,
    job_id: str,
    filename: str,
    result: dict | None,
    chosen: str,
) -> dict:
    outcome = result or {}
    segments = outcome.get("segments") or []
    payload = {
        "job_id": job_id,
        "filename": filename,
        "language": outcome.get("language"),
        "duration_seconds": outcome.get("duration_seconds"),
        "speakers": outcome.get("speakers") or [],
    }
    if chosen == "paragraph":
        payload["transcript"] = render_paragraphs(segments)
        return payload
    payload["segments"] = segments
    payload["transcript"] = outcome.get("transcript") or ""
    return payload


def normalize_transcript_format(value: str | None) -> str:
    cleaned = (value or "").strip().lower()
    if cleaned in {"", "segments", "segment"}:
        return "segments"
    if cleaned in {"paragraph", "paragraphs"}:
        return "paragraph"
    raise ValueError("format must be segments or paragraph.")


def speaker_order(segments: list[dict]) -> list[str]:
    seen: list[str] = []
    for segment in segments:
        speaker = str(segment.get("speaker") or "UNKNOWN")
        if speaker not in seen:
            seen.append(speaker)
    return seen


def duration_seconds(segments: list[dict]) -> float:
    if not segments:
        return 0.0
    return round(max(float(segment["end"]) for segment in segments), 3)
