import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import mongomock
from fastapi.testclient import TestClient

from app.jobs import JobStore, new_job_id, owner_id_for_token
from app.main import app
from app.storage import LocalAudioStorage


FAKE_RESULT = {
    "language": "en",
    "segments": [
        {
            "start": 0.0,
            "end": 1.2,
            "text": "Hello",
            "speaker": "SPEAKER_00",
        }
    ],
    "transcript": "SPEAKER_00: Hello",
    "speakers": ["SPEAKER_00"],
    "duration_seconds": 1.2,
}


def _fake_transcribe(audio_path, diarization_model, on_progress=None):
    if on_progress:
        on_progress(55)
    return dict(FAKE_RESULT)


def _slow_transcribe(audio_path, diarization_model, on_progress=None):
    time.sleep(0.6)
    return _fake_transcribe(audio_path, diarization_model, on_progress)


def _memory_store() -> JobStore:
    return JobStore(
        "mongodb://localhost",
        "transcriber_test",
        client=mongomock.MongoClient(),
        server_id="test-server",
    )


def _apply_test_settings(target, *, api_key: str = "") -> None:
    target.mongodb_uri = "mongodb://localhost"
    target.mongodb_db_name = "transcriber_test"
    target.mongodb_user = ""
    target.mongodb_pass = ""
    target.mongodb_auth_source = "admin"
    target.server_id = "test-server"
    target.heartbeat_interval_seconds = 10
    target.heartbeat_stale_seconds = 30
    target.max_concurrent_transcriptions = 1
    target.max_queued_jobs = 100
    target.job_retention_hours = 0
    target.max_audio_bytes = 1024 * 1024
    target.audio_download_timeout_seconds = 5
    target.allow_private_audio_urls = False
    target.allow_private_callback_urls = False
    target.audio_storage = "local"
    target.audio_dir = ""
    target.audio_s3_prefix = "transcriber/audio"
    target.aws_s3_bucket_name = ""
    target.aws_s3_region = "us-west-1"
    target.aws_access_key_id = ""
    target.aws_secret_access_key = ""
    target.api_key = api_key
    target.whisper_model = "small"
    target.device = "cpu"
    target.compute_type = "float32"
    target.hf_token = ""


class JobStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.source_dir = tempfile.TemporaryDirectory()
        self.store = _memory_store()
        self.storage = LocalAudioStorage(self.directory.name)

    def tearDown(self):
        self.store.close()
        self.directory.cleanup()
        self.source_dir.cleanup()

    def _audio(self, name: str = "call.wav") -> str:
        path = Path(self.source_dir.name) / name
        path.write_bytes(b"RIFFDATA")
        return str(path)

    def _queued_job(self, owner_id: str = "owner-a", key: str | None = None) -> tuple:
        audio_path = self._audio()
        job_id = new_job_id()
        audio_id = self.storage.save("call.wav", audio_path)
        job = self.store.create(
            owner_id=owner_id,
            filename="call.wav",
            audio_id=audio_id,
            result_format="segments",
            idempotency_key=key,
            job_id=job_id,
        )
        return job, audio_id

    def test_create_claim_complete_and_hide_other_owners(self):
        job, _audio_id = self._queued_job(key="call-1")

        self.assertTrue(job.job_id.startswith("tr_"))
        self.assertEqual(job.status, "queued")
        self.assertIsNone(self.store.get_for_owner(job.job_id, "owner-b"))

        claimed = self.store.claim_next()
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed.status, "processing")
        self.store.set_progress(job.job_id, 55)
        done = self.store.complete(job.job_id, FAKE_RESULT)

        self.assertEqual(done.status, "completed")
        self.assertEqual(done.progress, 100)
        self.assertEqual(done.result["transcript"], "SPEAKER_00: Hello")
        again = self.store.find_idempotent("owner-a", "call-1")
        self.assertEqual(again.job_id, job.job_id)

    def test_cancel_only_works_while_queued(self):
        job, _audio_id = self._queued_job()
        cancelled = self.store.cancel_queued(job.job_id, "owner-a")
        self.assertEqual(cancelled.status, "cancelled")

        other, _other_audio = self._queued_job()
        self.store.claim_next()
        still_processing = self.store.cancel_queued(other.job_id, "owner-a")
        self.assertEqual(still_processing.status, "processing")

    def test_recover_requeues_processing_jobs_that_still_have_audio(self):
        job, audio_id = self._queued_job()
        self.store.claim_next()
        self.store.recover_interrupted(self.storage.exists)
        recovered = self.store.get(job.job_id)

        self.assertTrue(self.storage.exists(audio_id))
        self.assertEqual(recovered.status, "queued")
        self.assertEqual(recovered.progress, 0)

    def test_local_storage_keeps_the_file_until_delete(self):
        source = self._audio()
        audio_id = self.storage.save("call.wav", source)
        path, temporary = self.storage.prepare(audio_id, "call.wav")
        self.assertFalse(temporary)
        self.assertTrue(Path(path).is_file())
        self.storage.delete(audio_id)
        self.assertFalse(self.storage.exists(audio_id))

    def test_local_storage_reports_available_disk(self):
        empty = self.storage.usage()
        self.assertEqual(empty["backend"], "local")
        self.assertGreater(empty["available_bytes"], 0)
        self.assertGreater(empty["available_gb"], 0)
        self.assertGreaterEqual(empty["total_bytes"], empty["available_bytes"])
        self.assertGreaterEqual(empty["total_gb"], empty["available_gb"])
        self.assertEqual(empty["queued_audio_files"], 0)

        source = self._audio()
        audio_id = self.storage.save("call.wav", source)
        used = self.storage.usage()
        self.assertEqual(used["queued_audio_files"], 1)
        self.assertGreater(used["queued_audio_bytes"], 0)
        self.assertIsNotNone(used["queued_audio_gb"])
        self.storage.delete(audio_id)

    def test_expire_old_deletes_finished_jobs_after_retention(self):
        old_job, _old_audio = self._queued_job()
        self.store.claim_next()
        self.store.complete(old_job.job_id, FAKE_RESULT)
        recent_job, _recent_audio = self._queued_job()
        self.store.claim_next()
        self.store.complete(recent_job.job_id, FAKE_RESULT)
        queued_job, _queued_audio = self._queued_job()

        eight_days_ago = (
            datetime.now(timezone.utc) - timedelta(days=8)
        ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        self.store.jobs.update_one(
            {"job_id": old_job.job_id},
            {"$set": {"completed_at": eight_days_ago}},
        )

        self.store.expire_old(168)
        self.assertIsNone(self.store.get(old_job.job_id))
        self.assertEqual(self.store.get(recent_job.job_id).status, "completed")
        self.assertEqual(self.store.get(queued_job.job_id).status, "queued")

        self.store.expire_old(0)
        self.assertEqual(self.store.get(recent_job.job_id).status, "completed")

    def test_heartbeat_reports_queue_and_offline_state(self):
        self._queued_job()
        live = self.store.write_heartbeat(
            state="idle",
            current_job_id=None,
            device="cpu",
            started_at="2026-12-28T08:00:00Z",
            storage=self.storage.usage(),
        )
        self.assertEqual(live["queued_jobs"], 1)
        self.assertGreater(live["available_storage_bytes"], 0)
        self.assertGreater(live["available_storage_gb"], 0)
        status = self.store.read_server_status(30)
        self.assertTrue(status["online"])
        self.assertEqual(status["queued_jobs"], 1)
        self.assertGreater(status["available_storage_bytes"], 0)
        self.assertGreater(status["available_storage_gb"], 0)
        self.assertEqual(status["storage"]["backend"], "local")

        self.store.mark_offline("2026-12-28T08:00:00Z", "cpu")
        offline = self.store.read_server_status(30)
        self.assertFalse(offline["online"])
        self.assertEqual(offline["state"], "offline")

    def test_pause_keeps_queued_jobs_and_blocks_claiming(self):
        job, _audio_id = self._queued_job()
        paused = self.store.set_processor_mode("paused")
        self.assertEqual(paused["mode"], "paused")
        self.assertTrue(paused["ready_to_deploy"])
        self.assertIsNone(self.store.claim_next())
        waiting = self.store.get(job.job_id)
        self.assertEqual(waiting.status, "queued")

        stored = self.store.servers.find_one({"server_id": "test-server"})
        self.assertEqual(stored["processor_mode"], "paused")
        self.store.write_heartbeat(
            state="paused",
            current_job_id=None,
            device="cpu",
            started_at="2026-12-28T08:00:00Z",
        )
        still_paused = self.store.servers.find_one({"server_id": "test-server"})
        self.assertEqual(still_paused["processor_mode"], "paused")

        self.store.set_processor_mode("running")
        claimed = self.store.claim_next()
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed.job_id, job.job_id)
        self.assertEqual(claimed.status, "processing")

    def test_owner_id_hashes_the_token(self):
        self.assertEqual(owner_id_for_token(""), "local")
        self.assertNotEqual(owner_id_for_token("secret-a"), owner_id_for_token("secret-b"))
        self.assertEqual(owner_id_for_token("secret-a"), owner_id_for_token("secret-a"))


class JobApiTests(unittest.TestCase):
    def setUp(self):
        self.mongo = mongomock.MongoClient()
        self.audio_dir = tempfile.TemporaryDirectory()
        self.settings_patch = patch("app.main.settings")
        self.worker_settings_patch = patch("app.worker.settings")
        self.main_settings = self.settings_patch.start()
        self.worker_settings = self.worker_settings_patch.start()
        _apply_test_settings(self.main_settings)
        _apply_test_settings(self.worker_settings)

        self.ffmpeg = patch("app.main.shutil.which", return_value="ffmpeg")
        self.model = patch("app.main.load_diarization_model", return_value=object())
        self.transcribe = patch(
            "app.worker.transcribe_and_diarize",
            side_effect=_fake_transcribe,
        )
        self.store = patch(
            "app.main.JobStore",
            side_effect=lambda uri, db_name, server_id=None: JobStore(
                uri,
                db_name,
                client=self.mongo,
                server_id=server_id or "test-server",
            ),
        )
        self.storage = patch(
            "app.main.build_audio_storage",
            return_value=LocalAudioStorage(self.audio_dir.name),
        )
        self.ffmpeg.start()
        self.model.start()
        self.transcribe.start()
        self.store.start()
        self.storage.start()
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.storage.stop()
        self.store.stop()
        self.transcribe.stop()
        self.model.stop()
        self.ffmpeg.stop()
        self.worker_settings_patch.stop()
        self.settings_patch.stop()
        self.mongo.close()
        self.audio_dir.cleanup()

    def _upload(self, **data):
        files = {"file": ("call.wav", b"RIFFDATA", "audio/wav")}
        return self.client.post("/transcribe", files=files, data=data)

    def _wait_for(self, job_id: str, status: str, timeout: float = 3) -> dict:
        deadline = time.time() + timeout
        last = {}
        while time.time() < deadline:
            response = self.client.get(f"/jobs/{job_id}")
            self.assertEqual(response.status_code, 200)
            last = response.json()
            if last["status"] == status:
                return last
            time.sleep(0.05)
        self.fail(f"job {job_id} stayed {last}")

    def test_transcribe_returns_a_job_and_result_after_polling(self):
        submitted = self._upload()
        self.assertEqual(submitted.status_code, 202)
        body = submitted.json()
        self.assertEqual(body["status"], "queued")
        self.assertTrue(body["job_id"].startswith("tr_"))

        status = self._wait_for(body["job_id"], "completed")
        self.assertEqual(status["progress"], 100)
        self.assertIsNone(status["error"])
        self.assertNotIn("call_id", status)

        result = self.client.get(f"/jobs/{body['job_id']}/result")
        self.assertEqual(result.status_code, 200)
        payload = result.json()
        self.assertEqual(payload["filename"], "call.wav")
        self.assertEqual(payload["segments"][0]["speaker"], "SPEAKER_00")
        self.assertEqual(payload["transcript"], "SPEAKER_00: Hello")

        paragraph = self.client.get(
            f"/jobs/{body['job_id']}/result",
            params={"format": "paragraph"},
        )
        self.assertEqual(paragraph.status_code, 200)
        self.assertEqual(paragraph.json()["transcript"], "SPEAKER_00: Hello")

    def test_result_is_unavailable_until_the_job_finishes(self):
        self.transcribe.stop()
        self.transcribe = patch(
            "app.worker.transcribe_and_diarize",
            side_effect=_slow_transcribe,
        )
        self.transcribe.start()

        submitted = self._upload()
        job_id = submitted.json()["job_id"]
        pending = self.client.get(f"/jobs/{job_id}/result")
        self.assertEqual(pending.status_code, 409)
        self._wait_for(job_id, "completed")

    def test_idempotency_key_returns_the_same_job(self):
        first = self._upload(idempotency_key="call-123")
        second = self._upload(idempotency_key="call-123")
        self.assertEqual(first.status_code, 202)
        self.assertEqual(second.status_code, 202)
        self.assertEqual(first.json()["job_id"], second.json()["job_id"])

    def test_queued_job_can_be_cancelled(self):
        self.transcribe.stop()
        self.transcribe = patch(
            "app.worker.transcribe_and_diarize",
            side_effect=_slow_transcribe,
        )
        self.transcribe.start()

        first = self._upload()
        second = self._upload()
        cancelled = self.client.delete(f"/jobs/{second.json()['job_id']}")
        self.assertEqual(cancelled.status_code, 200)
        self.assertEqual(cancelled.json()["status"], "cancelled")

        status = self.client.get(f"/jobs/{second.json()['job_id']}")
        self.assertEqual(status.json()["status"], "cancelled")
        self._wait_for(first.json()["job_id"], "completed")

        blocked = self.client.delete(f"/jobs/{first.json()['job_id']}")
        self.assertEqual(blocked.status_code, 409)

    def test_missing_job_is_not_found(self):
        response = self.client.get("/jobs/tr_missing")
        self.assertEqual(response.status_code, 404)

    def test_health_and_status_report_queue_counts(self):
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["mongodb_connected"])
        self.assertIn("queued_jobs", body)
        self.assertEqual(body["max_concurrent_transcriptions"], 1)
        self.assertGreater(body["available_storage_bytes"], 0)
        self.assertGreater(body["available_storage_gb"], 0)
        self.assertEqual(body["storage"]["backend"], "local")
        self.assertGreater(body["storage"]["available_bytes"], 0)
        self.assertGreater(body["storage"]["available_gb"], 0)

        status = self.client.get("/status")
        self.assertEqual(status.status_code, 200)
        payload = status.json()
        self.assertTrue(payload["online"])
        self.assertIn(payload["state"], {"idle", "transcribing"})
        self.assertIn("queued_jobs", payload)
        self.assertGreater(payload["available_storage_bytes"], 0)
        self.assertGreater(payload["available_storage_gb"], 0)
        self.assertEqual(payload["storage"]["backend"], "local")
        self.assertGreater(payload["storage"]["available_gb"], 0)

        listed = self.client.get("/jobs")
        self.assertEqual(listed.status_code, 200)
        self.assertIn("jobs", listed.json())

        schema = self.client.get("/openapi.json").json()
        fields = schema["components"]["schemas"]["Body_transcribe_audio_transcribe_post"][
            "properties"
        ]
        self.assertEqual(
            set(fields),
            {"file", "audio_url", "idempotency_key", "format", "callback"},
        )
        self.assertEqual(fields["audio_url"].get("examples"), [""])
        self.assertEqual(fields["callback"].get("examples"), [""])
        self.assertNotIn("/v1/calls/process", schema.get("paths", {}))
        self.assertNotIn("/summarize", schema.get("paths", {}))

        gone = self.client.post("/v1/calls/process")
        self.assertEqual(gone.status_code, 404)
        summarize = self.client.post("/summarize")
        self.assertEqual(summarize.status_code, 404)
        self.assertEqual(fields["idempotency_key"].get("examples"), [""])

    def test_callback_posts_the_requested_result_format(self):
        posted: list[tuple[str, dict]] = []

        async def fake_post(url, payload):
            posted.append((url, payload))

        with patch("app.callback.post_callback", side_effect=fake_post):
            submitted = self._upload(
                format="paragraph",
                callback="https://example.com/transcripts",
            )
            self.assertEqual(submitted.status_code, 202)
            job_id = submitted.json()["job_id"]
            self._wait_for(job_id, "completed")
            deadline = time.time() + 2
            while time.time() < deadline and not posted:
                time.sleep(0.05)

        self.assertEqual(len(posted), 1)
        url, payload = posted[0]
        self.assertEqual(url, "https://example.com/transcripts")
        result = self.client.get(f"/jobs/{job_id}/result")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(payload, result.json())
        self.assertEqual(payload["transcript"], "SPEAKER_00: Hello")
        self.assertNotIn("segments", payload)

        stored = self.mongo["transcriber_test"]["jobs"].find_one({"job_id": job_id})
        self.assertEqual(stored["callback_status"], "sent")

    def test_callback_is_sent_before_audio_cleanup_finishes(self):
        posted: list[dict] = []
        posted_at: list[float] = []
        delete_finished_at: list[float] = []

        async def fake_post(url, payload):
            posted_at.append(time.time())
            posted.append(payload)

        original_delete = LocalAudioStorage.delete

        def slow_delete(storage, audio_id):
            time.sleep(1)
            original_delete(storage, audio_id)
            delete_finished_at.append(time.time())

        with (
            patch("app.callback.post_callback", side_effect=fake_post),
            patch.object(LocalAudioStorage, "delete", slow_delete),
        ):
            submitted = self._upload(callback="https://example.com/transcripts")
            self.assertEqual(submitted.status_code, 202)
            job_id = submitted.json()["job_id"]
            self._wait_for(job_id, "completed")
            deadline = time.time() + 2
            while time.time() < deadline and (not posted or not delete_finished_at):
                time.sleep(0.02)

        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0]["job_id"], job_id)
        self.assertEqual(posted[0]["transcript"], "SPEAKER_00: Hello")
        self.assertTrue(delete_finished_at)
        self.assertLess(posted_at[0], delete_finished_at[0])

    def test_private_callback_url_is_rejected(self):
        submitted = self._upload(callback="http://127.0.0.1/hook")
        self.assertEqual(submitted.status_code, 400)
        self.assertIn("Callback URL", submitted.json()["detail"])

    def test_file_upload_works_when_optional_url_is_blank(self):
        submitted = self._upload(audio_url="")
        self.assertEqual(submitted.status_code, 202)
        self._wait_for(submitted.json()["job_id"], "completed")

        missing = self.client.post("/transcribe", data={"audio_url": ""})
        self.assertEqual(missing.status_code, 400)
        self.assertIn("file or as an audio URL", missing.json()["detail"])

        both = self.client.post(
            "/transcribe",
            files={"file": ("call.wav", b"RIFFDATA", "audio/wav")},
            data={"audio_url": "https://cdn.example.com/call.wav"},
        )
        self.assertEqual(both.status_code, 400)
        self.assertIn("not both", both.json()["detail"])

    def test_pause_finishes_the_current_job_and_holds_the_queue(self):
        self.transcribe.stop()
        self.transcribe = patch(
            "app.worker.transcribe_and_diarize",
            side_effect=_slow_transcribe,
        )
        self.transcribe.start()

        first = self._upload()
        first_id = first.json()["job_id"]
        self._wait_for(first_id, "processing")

        paused = self.client.post("/processor/pause")
        self.assertEqual(paused.status_code, 200)
        self.assertEqual(paused.json()["mode"], "paused")
        self.assertTrue(paused.json()["draining"])
        self.assertFalse(paused.json()["ready_to_deploy"])

        second = self._upload()
        second_id = second.json()["job_id"]
        self.assertEqual(second.status_code, 202)
        self.assertEqual(second.json()["status"], "queued")

        self._wait_for(first_id, "completed")
        held = self.client.get(f"/jobs/{second_id}")
        self.assertEqual(held.json()["status"], "queued")

        ready = self.client.get("/processor")
        self.assertEqual(ready.status_code, 200)
        self.assertTrue(ready.json()["paused"])
        self.assertTrue(ready.json()["ready_to_deploy"])
        self.assertEqual(ready.json()["queued_jobs"], 1)

        resumed = self.client.post("/processor/resume")
        self.assertEqual(resumed.status_code, 200)
        self.assertEqual(resumed.json()["mode"], "running")
        self._wait_for(second_id, "completed")


class JobAuthTests(unittest.TestCase):
    def setUp(self):
        self.mongo = mongomock.MongoClient()
        self.audio_dir = tempfile.TemporaryDirectory()
        self.settings_patch = patch("app.main.settings")
        self.worker_settings_patch = patch("app.worker.settings")
        self.main_settings = self.settings_patch.start()
        self.worker_settings = self.worker_settings_patch.start()
        _apply_test_settings(self.main_settings, api_key="secret-key")
        _apply_test_settings(self.worker_settings, api_key="secret-key")

        self.ffmpeg = patch("app.main.shutil.which", return_value="ffmpeg")
        self.model = patch("app.main.load_diarization_model", return_value=object())
        self.transcribe = patch(
            "app.worker.transcribe_and_diarize",
            side_effect=_fake_transcribe,
        )
        self.store = patch(
            "app.main.JobStore",
            side_effect=lambda uri, db_name, server_id=None: JobStore(
                uri,
                db_name,
                client=self.mongo,
                server_id=server_id or "test-server",
            ),
        )
        self.storage = patch(
            "app.main.build_audio_storage",
            return_value=LocalAudioStorage(self.audio_dir.name),
        )
        self.ffmpeg.start()
        self.model.start()
        self.transcribe.start()
        self.store.start()
        self.storage.start()
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.storage.stop()
        self.store.stop()
        self.transcribe.stop()
        self.model.stop()
        self.ffmpeg.stop()
        self.worker_settings_patch.stop()
        self.settings_patch.stop()
        self.mongo.close()
        self.audio_dir.cleanup()

    def test_job_routes_require_the_api_key(self):
        denied = self.client.post(
            "/transcribe",
            files={"file": ("call.wav", b"RIFFDATA", "audio/wav")},
        )
        self.assertEqual(denied.status_code, 401)

        allowed = self.client.post(
            "/transcribe",
            files={"file": ("call.wav", b"RIFFDATA", "audio/wav")},
            headers={"Authorization": "Bearer secret-key"},
        )
        self.assertEqual(allowed.status_code, 202)
        job_id = allowed.json()["job_id"]

        hidden = self.client.get(f"/jobs/{job_id}")
        self.assertEqual(hidden.status_code, 401)

        visible = self.client.get(
            f"/jobs/{job_id}",
            headers={"Authorization": "Bearer secret-key"},
        )
        self.assertEqual(visible.status_code, 200)

        status_denied = self.client.get("/status")
        self.assertEqual(status_denied.status_code, 401)

        processor_denied = self.client.post("/processor/pause")
        self.assertEqual(processor_denied.status_code, 401)
