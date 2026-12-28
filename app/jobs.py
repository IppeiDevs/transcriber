"""Persistent transcription jobs stored in MongoDB."""

from __future__ import annotations

import hashlib
import os
import socket
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from pymongo import ASCENDING, MongoClient, ReturnDocument
from pymongo.errors import DuplicateKeyError

JOB_STATUSES = (
    "queued",
    "processing",
    "completed",
    "failed",
    "cancelled",
)
ACTIVE_STATUSES = {"queued", "processing"}
SERVER_STATUSES = (
    "starting",
    "idle",
    "transcribing",
    "paused",
    "draining",
    "stopping",
    "offline",
)
PROCESSOR_MODES = ("running", "paused")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def owner_id_for_token(token: str) -> str:
    cleaned = (token or "").strip()
    if not cleaned:
        return "local"
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def new_job_id() -> str:
    return "tr_" + uuid.uuid4().hex


def default_server_id() -> str:
    return socket.gethostname().strip() or "transcriber"


@dataclass
class Job:
    job_id: str
    owner_id: str
    status: str
    progress: int
    created_at: str
    started_at: str | None
    completed_at: str | None
    error: str | None
    filename: str
    audio_id: str | None
    result_format: str
    idempotency_key: str | None
    result: dict | None
    callback_url: str | None = None
    callback_status: str | None = None

    def status_payload(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "progress": self.progress,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "filename": self.filename,
        }


class JobStore:
    def __init__(
        self,
        uri: str,
        db_name: str,
        *,
        client: MongoClient | None = None,
        server_id: str | None = None,
    ):
        if client is None:
            if not uri:
                raise RuntimeError("MONGODB_URI is required.")
            client = MongoClient(uri, serverSelectionTimeoutMS=8000)
        self.client = client
        self.db = client[db_name]
        self.jobs = self.db["jobs"]
        self.servers = self.db["server_status"]
        self.server_id = (server_id or default_server_id()).strip() or "transcriber"
        self._ensure_indexes()

    def ping(self) -> None:
        self.db.command("ping")

    def close(self) -> None:
        self.client.close()

    def _ensure_indexes(self) -> None:
        self.jobs.create_index("job_id", unique=True)
        self.jobs.create_index([("status", ASCENDING), ("created_at", ASCENDING)])
        self.jobs.create_index(
            [("owner_id", ASCENDING), ("idempotency_key", ASCENDING)],
            unique=True,
            partialFilterExpression={"idempotency_key": {"$type": "string"}},
        )
        self.servers.create_index("last_heartbeat_at")

    def queued_count(self) -> int:
        return self._count("queued")

    def processing_count(self) -> int:
        return self._count("processing")

    def completed_count(self) -> int:
        return self._count("completed")

    def failed_count(self) -> int:
        return self._count("failed")

    def _count(self, status: str) -> int:
        return int(self.jobs.count_documents({"status": status}))

    def get(self, job_id: str) -> Job | None:
        document = self.jobs.find_one({"job_id": job_id})
        return _job_from_doc(document) if document else None

    def get_for_owner(self, job_id: str, owner_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None or job.owner_id != owner_id:
            return None
        return job

    def find_idempotent(self, owner_id: str, idempotency_key: str) -> Job | None:
        key = (idempotency_key or "").strip()
        if not key:
            return None
        document = self.jobs.find_one(
            {"owner_id": owner_id, "idempotency_key": key}
        )
        return _job_from_doc(document) if document else None

    def list_jobs(
        self,
        *,
        status: str | None = None,
        owner_id: str | None = None,
        limit: int = 50,
    ) -> list[Job]:
        query: dict = {}
        if status:
            query["status"] = status
        if owner_id:
            query["owner_id"] = owner_id
        cursor = (
            self.jobs.find(query)
            .sort([("created_at", ASCENDING), ("job_id", ASCENDING)])
            .limit(max(1, min(limit, 200)))
        )
        return [_job_from_doc(document) for document in cursor]

    def create(
        self,
        *,
        owner_id: str,
        filename: str,
        audio_id: str,
        result_format: str,
        idempotency_key: str | None = None,
        job_id: str | None = None,
        callback_url: str | None = None,
    ) -> Job:
        key = (idempotency_key or "").strip() or None
        if key:
            existing = self.find_idempotent(owner_id, key)
            if existing is not None:
                return existing

        job = Job(
            job_id=job_id or new_job_id(),
            owner_id=owner_id,
            status="queued",
            progress=0,
            created_at=utc_now(),
            started_at=None,
            completed_at=None,
            error=None,
            filename=filename,
            audio_id=audio_id,
            result_format=result_format,
            idempotency_key=key,
            result=None,
            callback_url=(callback_url or "").strip() or None,
            callback_status="pending" if (callback_url or "").strip() else None,
        )
        try:
            self.jobs.insert_one(_job_to_doc(job))
        except DuplicateKeyError:
            if key:
                existing = self.find_idempotent(owner_id, key)
                if existing is not None:
                    return existing
            raise
        return job

    def _server_document(self) -> dict:
        return self.servers.find_one({"server_id": self.server_id}) or {}

    def processor_mode(self) -> str:
        mode = str(self._server_document().get("processor_mode") or "running")
        if mode not in PROCESSOR_MODES:
            return "running"
        return mode

    def set_processor_mode(self, mode: str) -> dict:
        if mode not in PROCESSOR_MODES:
            raise ValueError("mode must be running or paused.")
        self.servers.update_one(
            {"server_id": self.server_id},
            {
                "$set": {
                    "server_id": self.server_id,
                    "processor_mode": mode,
                    "processor_updated_at": utc_now(),
                }
            },
            upsert=True,
        )
        return self.processor_status()

    def processor_status(self, current_job_id: str | None = None) -> dict:
        document = self._server_document()
        mode = self.processor_mode()
        processing_jobs = self.processing_count()
        draining = mode == "paused" and (processing_jobs > 0 or bool(current_job_id))
        return {
            "mode": mode,
            "paused": mode == "paused",
            "draining": draining,
            "ready_to_deploy": mode == "paused" and processing_jobs == 0 and not current_job_id,
            "current_job_id": current_job_id,
            "queued_jobs": self.queued_count(),
            "processing_jobs": processing_jobs,
            "completed_jobs": self.completed_count(),
            "failed_jobs": self.failed_count(),
            "updated_at": document.get("processor_updated_at"),
        }

    def claim_next(self) -> Job | None:
        if self.processor_mode() == "paused":
            return None
        document = self.jobs.find_one_and_update(
            {"status": "queued"},
            {
                "$set": {
                    "status": "processing",
                    "started_at": utc_now(),
                    "progress": 10,
                    "error": None,
                    "server_id": self.server_id,
                }
            },
            sort=[("created_at", ASCENDING), ("job_id", ASCENDING)],
            return_document=ReturnDocument.AFTER,
        )
        if document is None:
            return None
        job = _job_from_doc(document)
        if self.processor_mode() == "paused":
            self.jobs.update_one(
                {"job_id": job.job_id, "status": "processing"},
                {
                    "$set": {
                        "status": "queued",
                        "started_at": None,
                        "progress": 0,
                        "server_id": None,
                    }
                },
            )
            return None
        return job

    def pending_callbacks(self, limit: int = 50) -> list[Job]:
        cursor = (
            self.jobs.find(
                {
                    "status": "completed",
                    "callback_url": {"$type": "string"},
                    "callback_status": {"$ne": "sent"},
                }
            )
            .sort([("completed_at", ASCENDING)])
            .limit(max(1, min(limit, 200)))
        )
        return [_job_from_doc(document) for document in cursor]

    def mark_callback_sent(self, job_id: str) -> None:
        self.jobs.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "callback_status": "sent",
                    "callback_sent_at": utc_now(),
                    "callback_error": None,
                }
            },
        )

    def mark_callback_failed(self, job_id: str, error: str) -> None:
        self.jobs.update_one(
            {"job_id": job_id},
            {
                "$set": {
                    "callback_status": "failed",
                    "callback_error": (error or "")[:300],
                }
            },
        )

    def set_progress(self, job_id: str, progress: int) -> None:
        value = max(0, min(99, int(progress)))
        self.jobs.update_one(
            {"job_id": job_id, "status": "processing"},
            {"$set": {"progress": value}},
        )

    def complete(self, job_id: str, result: dict) -> Job | None:
        document = self.jobs.find_one_and_update(
            {"job_id": job_id, "status": "processing"},
            {
                "$set": {
                    "status": "completed",
                    "progress": 100,
                    "completed_at": utc_now(),
                    "error": None,
                    "result": result,
                    "audio_id": None,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return _job_from_doc(document) if document else None

    def fail(self, job_id: str, error: str) -> Job | None:
        document = self.jobs.find_one_and_update(
            {"job_id": job_id, "status": {"$in": ["queued", "processing"]}},
            {
                "$set": {
                    "status": "failed",
                    "completed_at": utc_now(),
                    "error": error[:500],
                    "audio_id": None,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return _job_from_doc(document) if document else None

    def cancel_queued(self, job_id: str, owner_id: str) -> Job | None:
        job = self.get_for_owner(job_id, owner_id)
        if job is None:
            return None
        if job.status == "cancelled":
            return job
        if job.status != "queued":
            return job
        document = self.jobs.find_one_and_update(
            {"job_id": job_id, "owner_id": owner_id, "status": "queued"},
            {
                "$set": {
                    "status": "cancelled",
                    "completed_at": utc_now(),
                    "audio_id": None,
                    "error": None,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        return _job_from_doc(document) if document else self.get(job_id)

    def recover_interrupted(self, audio_exists) -> None:
        """Requeue jobs left processing after a crash when the audio is still stored."""
        for document in self.jobs.find({"status": "processing"}):
            audio_id = document.get("audio_id")
            if audio_exists(audio_id):
                self.jobs.update_one(
                    {"job_id": document["job_id"], "status": "processing"},
                    {
                        "$set": {
                            "status": "queued",
                            "started_at": None,
                            "progress": 0,
                            "error": None,
                            "server_id": None,
                        }
                    },
                )
            else:
                self.jobs.update_one(
                    {"job_id": document["job_id"], "status": "processing"},
                    {
                        "$set": {
                            "status": "failed",
                            "completed_at": utc_now(),
                            "error": "The transcription stopped before it finished.",
                            "audio_id": None,
                        }
                    },
                )

    def expire_old(self, retention_hours: int, delete_audio=None) -> None:
        if retention_hours <= 0:
            return
        cutoff = (
            datetime.now(timezone.utc) - timedelta(hours=retention_hours)
        ).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        for document in self.jobs.find(
            {
                "status": {"$in": ["completed", "failed", "cancelled"]},
                "completed_at": {"$lt": cutoff},
            }
        ):
            if delete_audio is not None:
                delete_audio(document.get("audio_id"))
            self.jobs.delete_one({"job_id": document["job_id"]})

    def write_heartbeat(
        self,
        *,
        state: str,
        current_job_id: str | None,
        device: str,
        started_at: str,
        online: bool = True,
        storage: dict | None = None,
    ) -> dict:
        now = utc_now()
        payload = {
            "server_id": self.server_id,
            "online": online,
            "state": state,
            "current_job_id": current_job_id,
            "queued_jobs": self.queued_count(),
            "processing_jobs": self.processing_count(),
            "completed_jobs": self.completed_count(),
            "failed_jobs": self.failed_count(),
            "device": device,
            "started_at": started_at,
            "last_heartbeat_at": now,
            "stopped_at": None if online else now,
        }
        if storage is not None:
            payload["storage"] = storage
            payload["available_storage_bytes"] = storage.get("available_bytes")
            payload["available_storage_gb"] = storage.get("available_gb")
        self.servers.update_one(
            {"server_id": self.server_id},
            {
                "$set": payload,
                "$setOnInsert": {"processor_mode": "running"},
            },
            upsert=True,
        )
        return payload

    def mark_offline(self, started_at: str, device: str) -> None:
        self.write_heartbeat(
            state="offline",
            current_job_id=None,
            device=device,
            started_at=started_at,
            online=False,
        )

    def read_server_status(self, stale_seconds: int) -> dict:
        document = self.servers.find_one({"server_id": self.server_id}) or {}
        last_heartbeat = document.get("last_heartbeat_at")
        parsed = parse_utc(last_heartbeat)
        stale = True
        if parsed is not None:
            age = (datetime.now(timezone.utc) - parsed).total_seconds()
            stale = age > stale_seconds
        online = bool(document.get("online")) and not stale
        state = document.get("state") or "offline"
        if not online:
            state = "offline"
        return {
            "server_id": self.server_id,
            "online": online,
            "state": state,
            "transcribing": online and state == "transcribing",
            "current_job_id": document.get("current_job_id") if online else None,
            "queued_jobs": self.queued_count(),
            "processing_jobs": self.processing_count(),
            "completed_jobs": self.completed_count(),
            "failed_jobs": self.failed_count(),
            "processor_mode": self.processor_mode(),
            "paused": self.processor_mode() == "paused",
            "draining": online and state == "draining",
            "ready_to_deploy": (
                self.processor_mode() == "paused"
                and self.processing_count() == 0
                and (not online or not document.get("current_job_id"))
            ),
            "device": document.get("device"),
            "started_at": document.get("started_at"),
            "last_heartbeat_at": last_heartbeat,
            "stopped_at": document.get("stopped_at"),
            "available_storage_bytes": document.get("available_storage_bytes"),
            "available_storage_gb": document.get("available_storage_gb"),
            "storage": document.get("storage"),
        }


def _job_to_doc(job: Job) -> dict:
    return {
        "job_id": job.job_id,
        "owner_id": job.owner_id,
        "status": job.status,
        "progress": job.progress,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "error": job.error,
        "filename": job.filename,
        "audio_id": job.audio_id,
        "result_format": job.result_format,
        "idempotency_key": job.idempotency_key,
        "result": job.result,
        "callback_url": job.callback_url,
        "callback_status": job.callback_status,
        "server_id": None,
    }


def _job_from_doc(document: dict) -> Job:
    result = document.get("result")
    if not isinstance(result, dict):
        result = None
    return Job(
        job_id=document["job_id"],
        owner_id=document["owner_id"],
        status=document["status"],
        progress=int(document.get("progress") or 0),
        created_at=document["created_at"],
        started_at=document.get("started_at"),
        completed_at=document.get("completed_at"),
        error=document.get("error"),
        filename=document["filename"],
        audio_id=document.get("audio_id"),
        result_format=document.get("result_format") or "segments",
        idempotency_key=document.get("idempotency_key"),
        result=result,
        callback_url=document.get("callback_url"),
        callback_status=document.get("callback_status"),
    )


def remove_file(path: str | None) -> None:
    if path and os.path.exists(path):
        os.remove(path)
