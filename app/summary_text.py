"""Parse a model summary into the fields stored for a phone call."""

from __future__ import annotations

import json

from app.transcript import clip_transcript

OUTCOMES = {
    "booked",
    "quote_requested",
    "information_only",
    "voicemail",
    "wrong_number",
    "not_interested",
    "unknown",
}
SENTIMENTS = {"positive", "neutral", "negative"}


def empty_recording_summary() -> dict:
    return {
        "overview": "No speech was detected in this recording.",
        "key_points": [],
        "action_items": [],
        "outcome": "unknown",
        "sentiment": "neutral",
    }


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            items.append(cleaned)
    return items[:12]


def normalize_summary(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("Summary was not a JSON object.")

    overview = payload.get("overview")
    if not isinstance(overview, str) or not overview.strip():
        raise ValueError("Summary is missing an overview.")

    outcome = payload.get("outcome")
    if isinstance(outcome, str) and outcome.strip().lower() in OUTCOMES:
        outcome_value = outcome.strip().lower()
    else:
        outcome_value = "unknown"

    sentiment = payload.get("sentiment")
    if isinstance(sentiment, str) and sentiment.strip().lower() in SENTIMENTS:
        sentiment_value = sentiment.strip().lower()
    else:
        sentiment_value = "neutral"

    return {
        "overview": overview.strip(),
        "key_points": _string_list(payload.get("key_points")),
        "action_items": _string_list(payload.get("action_items")),
        "outcome": outcome_value,
        "sentiment": sentiment_value,
    }


def strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned

    lines = cleaned.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_summary_text(text: str) -> dict:
    try:
        payload = json.loads(strip_json_fence(text))
    except json.JSONDecodeError as exc:
        raise ValueError("Summary was not valid JSON.") from exc
    return normalize_summary(payload)


def summary_user_message(transcript: str, context: str | None, limit: int) -> str:
    parts: list[str] = []
    if context and context.strip():
        parts.append(f"Business context:\n{context.strip()}")
    parts.append(f"Transcript:\n{clip_for_summary(transcript, limit)}")
    return "\n\n".join(parts)


def clip_for_summary(transcript: str, limit: int) -> str:
    return clip_transcript(transcript, limit)
