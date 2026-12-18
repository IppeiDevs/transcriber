"""Ask an OpenAI-compatible chat model for a structured call summary.

The process route does not call this. After transcription it uses app.generate
and returns only that API's answer text.
"""

from __future__ import annotations

import logging

import httpx

from app.config import settings
from app.summary_text import parse_summary_text, summary_user_message

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You summarize a phone call between a business and a caller.
The transcript is already split by speaker labels such as SPEAKER_00 and SPEAKER_01.
Write for the business owner who will read this in their dashboard.

Return a JSON object with these keys:
- overview: 2 to 4 sentences on what the call was about and how it ended
- key_points: array of short strings, only facts said in the call
- action_items: array of short strings for follow-ups that were requested or promised; use an empty array when there are none
- outcome: one of booked, quote_requested, information_only, voicemail, wrong_number, not_interested, unknown
- sentiment: one of positive, neutral, negative

Do not invent names, prices, dates, addresses, or promises that are not in the transcript.
If a detail is unclear, leave it out.
When one speaker is clearly the business and the other is the caller, call them the business and the caller.
Otherwise keep the speaker labels.
"""


async def create_summary(transcript: str, context: str | None) -> dict:
    if not settings.summary_api_key:
        raise RuntimeError("SUMMARY_API_KEY is not set.")

    payload = {
        "model": settings.summary_model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": summary_user_message(
                    transcript,
                    context,
                    settings.summary_input_chars,
                ),
            },
        ],
    }
    url = settings.summary_base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {settings.summary_api_key}"}
    timeout = httpx.Timeout(settings.summary_timeout_seconds)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(url, headers=headers, json=payload)
        if response.status_code == 400 and "response_format" in payload:
            logger.info("Summary model rejected JSON mode; retrying without it")
            payload.pop("response_format")
            response = await client.post(url, headers=headers, json=payload)

    if response.status_code >= 400:
        logger.error("Summary request failed with HTTP %s", response.status_code)
        raise RuntimeError(f"Summary request failed with HTTP {response.status_code}.")

    body = response.json()
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Summary response did not include any text.") from exc
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Summary response did not include any text.")
    return parse_summary_text(content)
