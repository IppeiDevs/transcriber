"""HTTP API for phone-recording transcription."""

from __future__ import annotations

import gc
import hmac
import logging
import shutil
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.audio import download_audio, write_upload
from app.config import settings
from app.jobs import Job, JobStore, new_job_id, owner_id_for_token, remove_file
from app.media import AudioFetchError, AudioInputError, validate_callback_url
from app.pipeline import load_diarization_model
from app.storage import build_audio_storage
from app.transcript import job_result_payload, normalize_transcript_format
from app.worker import TranscriptionWorker

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
bearer = HTTPBearer(auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required on PATH to read phone recordings.")

    logger.info("Starting transcriber")
    if not settings.mongodb_uri:
        raise RuntimeError("MONGODB_URI is required.")

    app.state.diarization_model = None
    app.state.job_store = JobStore(
        settings.mongodb_uri,
        settings.mongodb_db_name,
        server_id=settings.server_id or None,
    )
    app.state.job_store.ping()
    app.state.audio_storage = build_audio_storage(settings)
    app.state.worker = TranscriptionWorker(
        app.state.job_store,
        app.state.audio_storage,
        lambda: app.state.diarization_model,
        _public_error,
    )

    try:
        app.state.diarization_model = load_diarization_model()
        await app.state.worker.start()
        if not settings.api_key:
            logger.warning("API_KEY is empty. Set it before exposing this service.")
        logger.info(
            "Transcription model %s on %s (%s)",
            settings.whisper_model,
            settings.device,
            settings.compute_type,
        )
        logger.info(
            "Jobs are stored in MongoDB database %s",
            settings.mongodb_db_name,
        )
        yield
    finally:
        logger.info("Shutting down transcriber")
        worker = getattr(app.state, "worker", None)
        if worker is not None:
            await worker.stop()
        store = getattr(app.state, "job_store", None)
        if store is not None:
            store.close()
        app.state.diarization_model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.exception("GPU cleanup failed")


app = FastAPI(
    title="Transcriber",
    description="Queues a phone recording and returns a speaker-labeled transcript.",
    version="1.1.1",
    lifespan=lifespan,
)


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> str:
    expected = settings.api_key
    provided = ""
    if credentials and credentials.scheme.lower() == "bearer":
        provided = credentials.credentials

    if expected:
        if not provided or not hmac.compare_digest(provided, expected):
            raise HTTPException(status_code=401, detail="Unauthorized.")
        return owner_id_for_token(provided)

    return owner_id_for_token(provided)


@app.get("/health")
async def health_check(request: Request):
    store: JobStore | None = getattr(request.app.state, "job_store", None)
    mongo_ok = False
    queued_jobs = 0
    processing_jobs = 0
    if store is not None:
        try:
            store.ping()
            mongo_ok = True
            queued_jobs = store.queued_count()
            processing_jobs = store.processing_count()
        except Exception:
            logger.exception("MongoDB health check failed")
    worker = getattr(request.app.state, "worker", None)
    storage = _storage_payload(request)
    return {
        "status": "ok" if mongo_ok else "degraded",
        "service": "transcriber",
        "diarization_loaded": request.app.state.diarization_model is not None,
        "auth_required": bool(settings.api_key),
        "device": settings.device,
        "mongodb_connected": mongo_ok,
        "audio_storage": settings.audio_storage,
        "available_storage_bytes": (
            storage.get("available_bytes") if storage is not None else None
        ),
        "available_storage_gb": (
            storage.get("available_gb") if storage is not None else None
        ),
        "storage": storage,
        "queued_jobs": queued_jobs,
        "processing_jobs": processing_jobs,
        "transcribing": bool(worker and worker.current_job_id),
        "processor_mode": (
            store.processor_mode() if mongo_ok and store is not None else None
        ),
        "paused": bool(mongo_ok and store is not None and store.processor_mode() == "paused"),
        "ready_to_deploy": bool(
            mongo_ok
            and store is not None
            and store.processor_status(
                worker.current_job_id if worker else None
            )["ready_to_deploy"]
        ),
        "max_concurrent_transcriptions": settings.max_concurrent_transcriptions,
    }


def _storage_payload(request: Request) -> dict | None:
    storage = getattr(request.app.state, "audio_storage", None)
    if storage is None:
        return None
    try:
        return storage.usage()
    except Exception:
        logger.exception("Could not read available storage")
        return None


def _processor_payload(request: Request) -> dict:
    store: JobStore = request.app.state.job_store
    worker = getattr(request.app.state, "worker", None)
    return store.processor_status(worker.current_job_id if worker else None)


@app.get("/processor")
async def processor_status(
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    """Whether the GPU worker is running, paused, or draining the current job."""
    return _processor_payload(request)


@app.post("/processor/pause")
async def pause_processor(
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    """Stop claiming new jobs. The current transcription finishes, then the worker waits."""
    store: JobStore = request.app.state.job_store
    store.set_processor_mode("paused")
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.refresh()
    return _processor_payload(request)


@app.post("/processor/resume")
async def resume_processor(
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    """Resume claiming queued jobs after a pause or deploy."""
    store: JobStore = request.app.state.job_store
    store.set_processor_mode("running")
    worker = getattr(request.app.state, "worker", None)
    if worker is not None:
        worker.refresh()
    return _processor_payload(request)


@app.get("/status")
async def server_status(
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    """Queue counts and whether this server is currently transcribing."""
    store: JobStore = request.app.state.job_store
    payload = store.read_server_status(settings.heartbeat_stale_seconds)
    storage = _storage_payload(request)
    if storage is not None:
        payload["storage"] = storage
        payload["available_storage_bytes"] = storage.get("available_bytes")
        payload["available_storage_gb"] = storage.get("available_gb")
    return payload


@app.get("/jobs")
async def list_jobs(
    request: Request,
    owner_id: str = Depends(require_api_key),
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    if status and status not in {
        "queued",
        "processing",
        "completed",
        "failed",
        "cancelled",
    }:
        raise HTTPException(status_code=400, detail="Unknown job status.")
    jobs = request.app.state.job_store.list_jobs(
        status=status,
        owner_id=owner_id,
        limit=limit,
    )
    return {"jobs": [job.status_payload() for job in jobs]}


@app.post("/transcribe")
async def transcribe_audio(
    request: Request,
    owner_id: str = Depends(require_api_key),
    file: UploadFile | None = File(
        None,
        description="Recording file. Leave audio_url empty when you upload a file.",
    ),
    audio_url: str | None = Form(
        None,
        description="Public recording URL. Leave empty when you upload a file.",
        examples=[""],
    ),
    idempotency_key: str | None = Form(
        None,
        description="Optional retry key. Leave empty for a new job.",
        examples=[""],
    ),
    result_format: Literal["segments", "paragraph"] = Form(
        "segments",
        alias="format",
        description="segments returns the timed list. paragraph returns one line per speaker turn.",
    ),
    callback: str | None = Form(
        None,
        description="Optional URL that receives the transcript when the job completes. Leave empty to poll instead.",
        examples=[""],
    ),
):
    """Queue a recording and return a job ID. Poll GET /jobs/{job_id} for status."""
    job = await _enqueue_recording(
        request,
        owner_id=owner_id,
        file=file,
        audio_url=audio_url,
        idempotency_key=idempotency_key,
        result_format=result_format,
        callback=callback,
    )
    return JSONResponse(
        status_code=202,
        content={
            "job_id": job.job_id,
            "status": job.status,
        },
    )


@app.get("/jobs/{job_id}")
async def job_status(
    job_id: str,
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    job = _owned_job(request, job_id, owner_id)
    return job.status_payload()


@app.get("/jobs/{job_id}/result")
async def job_result(
    job_id: str,
    request: Request,
    owner_id: str = Depends(require_api_key),
    result_format: str | None = Query(
        None,
        alias="format",
        description="segments or paragraph. Defaults to the format sent with the job.",
    ),
):
    job = _owned_job(request, job_id, owner_id)
    if job.status != "completed" or not job.result:
        raise HTTPException(
            status_code=409,
            detail=_result_unavailable(job),
        )

    try:
        chosen = normalize_transcript_format(result_format or job.result_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return job_result_payload(
        job_id=job.job_id,
        filename=job.filename,
        result=job.result,
        chosen=chosen,
    )


@app.delete("/jobs/{job_id}")
async def cancel_job(
    job_id: str,
    request: Request,
    owner_id: str = Depends(require_api_key),
):
    store: JobStore = request.app.state.job_store
    job = store.get_for_owner(job_id, owner_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status == "cancelled":
        return {"job_id": job.job_id, "status": "cancelled"}
    if job.status != "queued":
        raise HTTPException(
            status_code=409,
            detail="Only a queued job can be cancelled.",
        )

    cancelled = store.cancel_queued(job_id, owner_id)
    if cancelled is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if cancelled.status != "cancelled":
        raise HTTPException(
            status_code=409,
            detail="Only a queued job can be cancelled.",
        )
    request.app.state.audio_storage.delete(job.audio_id)
    request.app.state.worker.notify()
    return {"job_id": cancelled.job_id, "status": "cancelled"}


async def _enqueue_recording(
    request: Request,
    *,
    owner_id: str,
    file: UploadFile | None,
    audio_url: str | None,
    idempotency_key: str | None,
    result_format: str,
    callback: str | None = None,
) -> Job:
    store: JobStore = request.app.state.job_store
    storage = request.app.state.audio_storage
    worker: TranscriptionWorker = request.app.state.worker

    cleaned_url = _optional_form_text(audio_url)
    has_file = file is not None and bool(file.filename)
    has_url = bool(cleaned_url)
    if not has_file and not has_url:
        raise HTTPException(
            status_code=400,
            detail="Send a recording as a file or as an audio URL.",
        )
    if has_file and has_url:
        raise HTTPException(
            status_code=400,
            detail="Send either a file or an audio URL, not both.",
        )

    cleaned_key = _optional_form_text(idempotency_key)
    if len(cleaned_key) > 128:
        raise HTTPException(status_code=400, detail="idempotency_key is too long.")

    cleaned_callback = _optional_form_text(callback)
    if cleaned_callback:
        try:
            cleaned_callback = validate_callback_url(
                cleaned_callback,
                allow_private=settings.allow_private_callback_urls,
            )
        except AudioInputError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        cleaned_callback = ""

    try:
        chosen = normalize_transcript_format(result_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if cleaned_key:
        existing = store.find_idempotent(owner_id, cleaned_key)
        if existing is not None:
            if file is not None:
                await file.close()
            return existing

    if store.queued_count() >= settings.max_queued_jobs:
        raise HTTPException(
            status_code=429,
            detail="The transcription queue is full. Try again later.",
        )

    temp_path = None
    audio_id = None
    try:
        if has_file:
            assert file is not None
            temp_path, filename = await write_upload(file, settings.max_audio_bytes)
        else:
            temp_path, filename = await download_audio(
                cleaned_url,
                max_bytes=settings.max_audio_bytes,
                timeout_seconds=settings.audio_download_timeout_seconds,
                allow_private=settings.allow_private_audio_urls,
            )

        job_id = new_job_id()
        audio_id = storage.save(filename, temp_path)
        job = store.create(
            owner_id=owner_id,
            filename=filename,
            audio_id=audio_id,
            result_format=chosen,
            idempotency_key=cleaned_key or None,
            job_id=job_id,
            callback_url=cleaned_callback or None,
        )
        if job.job_id != job_id:
            storage.delete(audio_id)
            audio_id = None
            return job

        audio_id = None
        worker.notify()
        return job
    except AudioInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AudioFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        remove_file(temp_path)
        if audio_id:
            storage.delete(audio_id)
        if file is not None:
            await file.close()


def _owned_job(request: Request, job_id: str, owner_id: str) -> Job:
    job = request.app.state.job_store.get_for_owner(job_id, owner_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


def _result_unavailable(job: Job) -> str:
    if job.status == "failed":
        return job.error or "Transcription failed."
    if job.status == "cancelled":
        return "The transcription job was cancelled."
    return "The transcription is not finished yet."


def _optional_form_text(value: str | None) -> str:
    return (value or "").strip()


def _public_error(prefix: str, exc: Exception) -> str:
    message = f"{prefix}: {exc}".replace("\n", " ")
    for secret in (
        settings.api_key,
        settings.hf_token,
        settings.mongodb_uri,
        settings.mongodb_pass,
    ):
        if secret:
            message = message.replace(secret, "[redacted]")
    return message[:500]


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1)
