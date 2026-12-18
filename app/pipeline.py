"""Whisper transcription and speaker diarization.

VRAM strategy matches reference/whisperx-api: keep the diarization model loaded,
load the transcription model for one recording, then free it before diarization.
"""

from __future__ import annotations

import gc
import logging

from app.config import settings
from app.transcript import (
    duration_seconds,
    render_transcript,
    segments_from_result,
    speaker_order,
)

logger = logging.getLogger(__name__)


def assert_device_ready(torch_module) -> None:
    if settings.device == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError(
            "DEVICE is cuda, but this machine has no CUDA device. "
            "Install a GPU driver, or set DEVICE=cpu and COMPUTE_TYPE=int8."
        )
    if settings.device == "cpu" and settings.compute_type == "float16":
        logger.warning("COMPUTE_TYPE=float16 does not run on CPU. Use int8.")


def load_diarization_model():
    import torch
    from huggingface_hub import get_token
    from whisperx.diarize import DiarizationPipeline

    assert_device_ready(torch)
    token = settings.hf_token or get_token()
    if not token:
        raise RuntimeError(
            "A Hugging Face token is required. Set HF_TOKEN, or log in with "
            "huggingface-cli. The diarization model page must be accepted on that account."
        )

    logger.info("Loading diarization model %s", settings.diarization_model)
    return DiarizationPipeline(
        model_name=settings.diarization_model,
        token=token,
        device=settings.device,
    )


def load_whisper_model():
    import whisperx

    logger.info("Loading transcription model %s", settings.whisper_model)
    return whisperx.load_model(
        settings.whisper_model,
        settings.device,
        compute_type=settings.compute_type,
        language=settings.language,
    )


def _release_gpu(torch_module) -> None:
    gc.collect()
    try:
        if torch_module.cuda.is_available():
            torch_module.cuda.empty_cache()
    except Exception:
        logger.exception("GPU cache cleanup failed")


def transcribe_and_diarize(audio_path: str, diarization_model) -> dict:
    import torch
    import whisperx

    whisper_model = None
    try:
        audio = whisperx.load_audio(audio_path)
        whisper_model = load_whisper_model()
        logger.info("Transcribing audio")
        result = whisper_model.transcribe(audio, batch_size=settings.batch_size)
    finally:
        whisper_model = None
        _release_gpu(torch)

    logger.info("Running speaker diarization")
    try:
        diarize_segments = diarization_model(audio)
        result = whisperx.assign_word_speakers(diarize_segments, result)
    except Exception:
        logger.exception(
            "Speaker diarization failed; returning the transcript without speakers"
        )

    segments = segments_from_result(result if isinstance(result, dict) else {})
    language = result.get("language") if isinstance(result, dict) else None
    return {
        "language": language,
        "segments": segments,
        "transcript": render_transcript(segments),
        "speakers": speaker_order(segments),
        "duration_seconds": duration_seconds(segments),
    }
