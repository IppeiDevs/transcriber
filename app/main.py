"""HTTP API for phone-recording transcription and summaries."""

from __future__ import annotations

import asyncio
import gc
import hmac
import logging
import os
import shutil
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.audio import download_audio, write_upload
from app.config import settings
from app.generate import generate_summary
from app.media import AudioFetchError, AudioInputError
from app.pipeline import load_diarization_model, transcribe_and_diarize
from app.transcript import normalize_transcript_format, render_paragraphs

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
    app.state.diarization_model = None
    app.state.transcription_lock = asyncio.Lock()

    try:
        app.state.diarization_model = load_diarization_model()
        if not settings.api_key:
            logger.warning("API_KEY is empty. Set it before exposing this service.")
        logger.info(
            "Transcription model %s on %s (%s)",
            settings.whisper_model,
            settings.device,
            settings.compute_type,
        )
        logger.info(
            "Call summaries use %s model %s",
            settings.ollama_base_url,
            settings.ollama_model,
        )
        yield
    finally:
        logger.info("Shutting down transcriber")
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
    description="Transcribes a phone recording, labels speakers, and writes a short summary.",
    version="1.0.0",
    lifespan=lifespan,
)


def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
) -> None:
    expected = settings.api_key
    if not expected:
        return

    provided = ""
    if credentials and credentials.scheme.lower() == "bearer":
        provided = credentials.credentials
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Unauthorized.")


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "transcriber",
        "diarization_loaded": app.state.diarization_model is not None,
        "summarization_configured": bool(settings.ollama_base_url),
        "auth_required": bool(settings.api_key),
        "device": settings.device,
    }


@app.post("/transcribe", dependencies=[Depends(require_api_key)])
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    result_format: Literal["segments", "paragraph"] = Form(
        "segments",
        alias="format",
        description="segments returns the timed list. paragraph returns one line per speaker turn.",
    ),
):
    """A file in. segments is the timed list. paragraph is one line per speaker turn."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    try:
        chosen = normalize_transcript_format(result_format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    temp_path = None
    try:
        temp_path, filename = await write_upload(file, settings.max_audio_bytes)
        outcome = await _transcribe(request, temp_path)
        if chosen == "paragraph":
            return {
                "filename": filename,
                "language": outcome["language"],
                "transcript": render_paragraphs(outcome["segments"]),
            }
        return {
            "filename": filename,
            "language": outcome["language"],
            "segments": outcome["segments"],
        }
    except AudioInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        _remove(temp_path)
        await file.close()


@app.post("/v1/calls/process", dependencies=[Depends(require_api_key)])
async def process_call(
    request: Request,
    file: UploadFile | None = File(None),
    audio_url: str | None = Form(None),
    audio_username: str | None = Form(None),
    audio_password: str | None = Form(None),
    call_id: str | None = Form(None),
    context: str | None = Form(None),
    summarize: str | None = Form(
        None,
        description="true or false. Defaults to true. false transcribes only and does not call the summarizer.",
    ),
):
    """Transcribe a recording and, unless summarize is false, summarize the call."""
    has_file = file is not None and bool(file.filename)
    has_url = bool(audio_url and audio_url.strip())
    if has_file == has_url:
        raise HTTPException(
            status_code=400,
            detail="Send one recording, either as a file or as an audio URL.",
        )

    cleaned_call_id = (call_id or "").strip()
    if len(cleaned_call_id) > 128:
        raise HTTPException(status_code=400, detail="call_id is too long.")

    username = (audio_username or "").strip() or None
    password = audio_password if audio_password else None
    if (username is None) != (password is None):
        raise HTTPException(
            status_code=400,
            detail="Send both the audio username and password, or neither.",
        )

    cleaned_context = (context or "").strip()
    if len(cleaned_context) > 2000:
        cleaned_context = cleaned_context[:2000]

    temp_path = None
    try:
        if has_file:
            assert file is not None
            temp_path, filename = await write_upload(file, settings.max_audio_bytes)
        else:
            temp_path, filename = await download_audio(
                audio_url or "",
                username=username,
                password=password,
                max_bytes=settings.max_audio_bytes,
                timeout_seconds=settings.audio_download_timeout_seconds,
                allow_private=settings.allow_private_audio_urls,
            )

        outcome = await _transcribe(request, temp_path)
        summary, summary_error = await _summarize(
            outcome["transcript"],
            cleaned_context or None,
            enabled=_wants_summary(summarize),
        )
        return {
            "call_id": cleaned_call_id or None,
            "filename": filename,
            "language": outcome["language"],
            "duration_seconds": outcome["duration_seconds"],
            "speakers": outcome["speakers"],
            "segments": outcome["segments"],
            "transcript": outcome["transcript"],
            "summary": summary,
            "summary_error": summary_error,
        }
    except AudioInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AudioFetchError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        _remove(temp_path)
        if file is not None:
            await file.close()


async def _transcribe(request: Request, temp_path: str) -> dict:
    if request.app.state.diarization_model is None:
        raise HTTPException(status_code=503, detail="Diarization model is not loaded.")

    async with request.app.state.transcription_lock:
        try:
            return transcribe_and_diarize(
                temp_path,
                request.app.state.diarization_model,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Transcription failed")
            raise HTTPException(
                status_code=500,
                detail=_public_error("Transcription failed", exc),
            ) from exc


def _wants_summary(value: str | None) -> bool:
    if value is None or not value.strip():
        return True
    return value.strip().lower() not in {"0", "false", "no", "off"}


async def _summarize(
    transcript: str,
    context: str | None,
    *,
    enabled: bool,
) -> tuple[str | None, str | None]:
    if not enabled:
        return None, None
    if not transcript.strip():
        return "No speech was detected in this recording.", None

    try:
        return await generate_summary(transcript, context), None
    except Exception:
        logger.exception("Summarization failed")
        return None, "The recording was transcribed, but the summary could not be created."


def _public_error(prefix: str, exc: Exception) -> str:
    message = f"{prefix}: {exc}".replace("\n", " ")
    for secret in (settings.api_key, settings.summary_api_key, settings.hf_token):
        if secret:
            message = message.replace(secret, "[redacted]")
    return message[:500]


def _remove(path: str | None) -> None:
    if path and os.path.exists(path):
        os.remove(path)


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    uvicorn.run(app, host=settings.host, port=settings.port, workers=1)
