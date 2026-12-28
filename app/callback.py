"""POST a finished transcript to the caller's callback URL."""

from __future__ import annotations

import asyncio
import logging

import httpx

from app.config import settings
from app.jobs import Job, JobStore
from app.media import AudioInputError, validate_callback_url
from app.transcript import job_result_payload, normalize_transcript_format

logger = logging.getLogger(__name__)

CALLBACK_ATTEMPTS = 3
CALLBACK_TIMEOUT_SECONDS = 15.0


def result_for_callback(job: Job) -> dict:
    chosen = normalize_transcript_format(job.result_format)
    return job_result_payload(
        job_id=job.job_id,
        filename=job.filename,
        result=job.result,
        chosen=chosen,
    )


async def post_callback(url: str, payload: dict) -> None:
    timeout = httpx.Timeout(CALLBACK_TIMEOUT_SECONDS)
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False) as client:
        response = await client.post(url, json=payload)
    if response.status_code >= 400:
        raise RuntimeError(f"Callback returned HTTP {response.status_code}.")


async def deliver_job_callback(store: JobStore, job: Job) -> None:
    url = (job.callback_url or "").strip()
    if not url or job.status != "completed" or not job.result:
        return
    if job.callback_status == "sent":
        return

    last_error = "The callback could not be delivered."
    for attempt in range(1, CALLBACK_ATTEMPTS + 1):
        try:
            checked = validate_callback_url(
                url,
                allow_private=settings.allow_private_callback_urls,
            )
            await post_callback(checked, result_for_callback(job))
            store.mark_callback_sent(job.job_id)
            logger.info("Callback delivered for job %s", job.job_id)
            return
        except (AudioInputError, httpx.HTTPError, RuntimeError) as exc:
            last_error = str(exc)[:300]
            logger.warning(
                "Callback attempt %s failed for job %s: %s",
                attempt,
                job.job_id,
                last_error,
            )
            if attempt < CALLBACK_ATTEMPTS:
                await asyncio.sleep(attempt)
        except Exception:
            logger.exception("Callback failed for job %s", job.job_id)
            last_error = "The callback could not be delivered."
            if attempt < CALLBACK_ATTEMPTS:
                await asyncio.sleep(attempt)

    store.mark_callback_failed(job.job_id, last_error)


async def deliver_pending_callbacks(store: JobStore) -> None:
    for job in store.pending_callbacks():
        await deliver_job_callback(store, job)
