"""Ask the local generate API for a call summary and keep only its answer."""

from __future__ import annotations

import logging
import re

import httpx

from app.config import settings
from app.transcript import clip_transcript

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SUMMARY_INSTRUCTION = """Summarize this phone call for the business owner.
Write a short summary of what the call was about, the important facts that were said, any follow-ups that were requested or promised, and how the call ended.
Use only what is in the transcript. Do not invent names, prices, dates, addresses, or promises.
"""


def call_summary_prompt(transcript: str, context: str | None, limit: int) -> str:
    parts = [SUMMARY_INSTRUCTION.strip()]
    if context and context.strip():
        parts.append(f"Business context:\n{context.strip()}")
    parts.append(f"Transcript:\n{clip_transcript(transcript, limit)}")
    return "\n\n".join(parts)


def response_text(body: object) -> str:
    """Keep the answer text. Drop thinking, token ids, and timing fields."""
    if not isinstance(body, dict):
        raise RuntimeError("Generate response was not a JSON object.")
    text = body.get("response")
    if not isinstance(text, str):
        raise RuntimeError("Generate response did not include any text.")
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = cleaned.strip()
    if not cleaned:
        raise RuntimeError("Generate response did not include any text.")
    return cleaned


async def generate_summary(transcript: str, context: str | None) -> str:
    prompt = call_summary_prompt(
        transcript,
        context,
        settings.summary_input_chars,
    )
    payload = {
        "model": settings.ollama_model,
        "prompt": prompt,
        "stream": False,
    }
    url = settings.ollama_base_url.rstrip("/") + "/api/generate"
    timeout = httpx.Timeout(settings.ollama_timeout_seconds)

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(url, json=payload)

    if response.status_code >= 400:
        logger.error("Generate request failed with HTTP %s", response.status_code)
        raise RuntimeError(f"Generate request failed with HTTP {response.status_code}.")

    return response_text(response.json())
