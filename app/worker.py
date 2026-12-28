"""GPU worker that transcribes queued jobs independently of HTTP requests."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from app.callback import deliver_job_callback, deliver_pending_callbacks
from app.config import settings
from app.jobs import Job, JobStore, remove_file, utc_now
from app.pipeline import transcribe_and_diarize
from app.storage import AudioStorage

logger = logging.getLogger(__name__)


class TranscriptionWorker:
    def __init__(
        self,
        store: JobStore,
        storage: AudioStorage,
        get_model: Callable[[], object | None],
        public_error: Callable[[str, Exception], str],
    ):
        self.store = store
        self.storage = storage
        self.get_model = get_model
        self.public_error = public_error
        self._wake = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._callback_tasks: set[asyncio.Task] = set()
        self._stopping = False
        self.current_job_id: str | None = None
        self.started_at = utc_now()

    def notify(self) -> None:
        self._wake.set()

    def state(self) -> str:
        if self._stopping:
            return "stopping"
        paused = self.store.processor_mode() == "paused"
        if self.current_job_id:
            return "draining" if paused else "transcribing"
        if paused:
            return "paused"
        return "idle"

    def refresh(self) -> None:
        self._write_heartbeat()
        self.notify()

    async def start(self) -> None:
        self.store.recover_interrupted(self.storage.exists)
        self._expire()
        self._stopping = False
        self.started_at = utc_now()
        count = settings.max_concurrent_transcriptions
        logger.info("Starting %s transcription worker(s)", count)
        if self.store.processor_mode() == "paused":
            logger.info("Processor is paused. Queued jobs will wait until resume.")
        self._write_heartbeat()
        self._start_callback_task(deliver_pending_callbacks(self.store))
        self._tasks.append(asyncio.create_task(self._heartbeat()))
        for index in range(count):
            self._tasks.append(asyncio.create_task(self._run(index)))

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        if self._callback_tasks:
            await asyncio.gather(*self._callback_tasks, return_exceptions=True)
        self._callback_tasks.clear()
        try:
            self.store.mark_offline(self.started_at, settings.device)
        except Exception:
            logger.exception("Could not mark the transcriber offline")

    async def _heartbeat(self) -> None:
        while not self._stopping:
            self._write_heartbeat()
            self._expire()
            try:
                await asyncio.sleep(settings.heartbeat_interval_seconds)
            except asyncio.CancelledError:
                break

    async def _run(self, index: int) -> None:
        logger.info("Transcription worker %s is ready", index)
        while not self._stopping:
            if self.store.processor_mode() == "paused":
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=2)
                except asyncio.TimeoutError:
                    self._expire()
                continue
            job = self.store.claim_next()
            if job is None:
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=2)
                except asyncio.TimeoutError:
                    self._expire()
                continue
            await self._process(job)

    async def _process(self, job: Job) -> None:
        audio_path = None
        cleanup_temp = False
        self.current_job_id = job.job_id
        self._write_heartbeat()
        try:
            model = self.get_model()
            if model is None:
                raise RuntimeError("Diarization model is not loaded.")
            audio_path, cleanup_temp = await asyncio.to_thread(
                self.storage.prepare,
                job.audio_id,
                job.filename,
            )

            def on_progress(value: int) -> None:
                self.store.set_progress(job.job_id, value)

            outcome = await asyncio.to_thread(
                transcribe_and_diarize,
                audio_path,
                model,
                on_progress,
            )
            finished = self.store.complete(job.job_id, outcome)
            logger.info("Job %s completed", job.job_id)
            if finished is not None:
                self._start_callback_task(deliver_job_callback(self.store, finished))
                await asyncio.sleep(0)
        except Exception as exc:
            logger.exception("Job %s failed", job.job_id)
            self.store.fail(
                job.job_id,
                self.public_error("Transcription failed", exc),
            )
        finally:
            if cleanup_temp:
                await asyncio.to_thread(remove_file, audio_path)
            await asyncio.to_thread(self.storage.delete, job.audio_id)
            self.current_job_id = None
            self._write_heartbeat()

    def _start_callback_task(self, work) -> None:
        task = asyncio.create_task(work)
        self._callback_tasks.add(task)
        task.add_done_callback(self._callback_tasks.discard)

    def _expire(self) -> None:
        try:
            self.store.expire_old(settings.job_retention_hours, self.storage.delete)
        except Exception:
            logger.exception("Expired job cleanup failed")

    def _write_heartbeat(self) -> None:
        try:
            self.store.write_heartbeat(
                state=self.state(),
                current_job_id=self.current_job_id,
                device=settings.device,
                started_at=self.started_at,
                online=not self._stopping,
                storage=self._storage_usage(),
            )
        except Exception:
            logger.exception("Heartbeat update failed")

    def _storage_usage(self) -> dict | None:
        try:
            return self.storage.usage()
        except Exception:
            logger.exception("Could not read available storage")
            return None
