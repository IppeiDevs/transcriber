# Transcriber

Python service that turns a phone recording into a speaker-labeled transcript. It is a separate process from the Nest API. The dashboard still owns calls, students, and billing. This process only reads audio and writes transcripts. Summarization lives on a separate server.

The transcription path follows the working sample in `reference/whisperx-api`. The speaker model stays loaded. The transcription model is loaded for one recording, then released before speakers are assigned.

This service runs on a RunPod GPU server. Transcription uses Whisper `small` on `cuda` with `float16`. The laptop GPU snapshot is the `v1` tag. The Nest API hosts are not this machine.

## Run it

Start the server with the virtual environment's Python. On this PC, `python` is 3.14 and does not have WhisperX. Command Prompt has no `source` command, so do not activate a shell first.

```bat
cd C:\Users\barba\OneDrive\Documents\Ippei\ippei-dashboard\transcriber
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Create `.venv` first if that folder is missing. See Fresh environment. Copy `.env.example` to `.env` before the first start, unless the process environment already provides the secrets. A variable already set in the OS is used first. `.env` fills only missing or empty values.

`ffmpeg` must be on `PATH`. The diarization model requires a Hugging Face token whose account has accepted `pyannote/speaker-diarization-community-1`. Put that token in `HF_TOKEN` when the Hugging Face CLI is not already logged in. Set `MONGODB_URI`, `MONGODB_USER`, `MONGODB_PASS`, `MONGODB_AUTH_SOURCE`, and `MONGODB_DB_NAME` the same way as the backend. The GPU server can be stopped; queued jobs, transcripts, and the last heartbeat stay in MongoDB.

Open http://127.0.0.1:8000/docs, submit a recording to `POST /transcribe`, then poll the job until the transcript is ready.

## Endpoints

`GET /health` is open even when `API_KEY` is set. It stays available while a recording is being transcribed. Use one uvicorn worker. Both `GET /health` and `GET /status` include `available_storage_gb`, `available_storage_bytes`, and a `storage` object. Gigabyte values are rounded to two decimals. For local files that is free space on the disk that holds `AUDIO_DIR`, plus how many queued recordings are sitting there. For S3, queued object counts come from the bucket prefix, and available storage is free space on the local temp disk used for uploads and downloads.

`GET /status` reports whether this server is online, idle, paused, draining, or transcribing, plus queued, processing, completed, and failed counts. `GET /jobs` lists jobs for the current API key. The same counts, heartbeat, and last storage snapshot are written to the MongoDB `server_status` collection, so the queue can still be inspected after the GPU server is switched off. A heartbeat older than `HEARTBEAT_STALE_SECONDS` means the server is offline.

The GPU worker runs independently of incoming HTTP requests. One recording is transcribed at a time. Extra jobs stay queued in MongoDB.

For a deploy, pause the processor, wait until the current job finishes, then stop the server. Queued jobs stay in MongoDB. After the new process is up, resume the processor so the rest of the queue runs. The pause flag is `processor_mode` on this server's `server_status` document, so a restart stays paused until you toggle it back on. New uploads still queue while paused.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/processor/pause"
curl.exe "http://127.0.0.1:8000/processor"
curl.exe -X POST "http://127.0.0.1:8000/processor/resume"
```

`GET /processor` returns `mode`, `draining`, and `ready_to_deploy`. Deploy only when `ready_to_deploy` is true. You can also set `processor_mode` to `paused` or `running` on the `server_status` document for this server. Keep `TRANSCRIBER_SERVER_ID` stable so a restart reads the same document.

Queued recordings are stored as files, not as MongoDB chunks. With `AUDIO_STORAGE=local`, the request writes a short-lived temp file, then copies it into `AUDIO_DIR` (`transcriber/data/audio` by default). With `AUDIO_STORAGE=s3`, that file is uploaded to `AWS_S3_BUCKET_NAME` under `AUDIO_S3_PREFIX`. The job row in MongoDB keeps only `audio_id`. After transcription, the stored recording is deleted and the transcript stays on the job document. Local storage lets WhisperX read the saved file directly. S3 storage downloads a temp copy for WhisperX, then deletes that temp file.

`POST /transcribe` queues a recording and returns immediately with HTTP 202. Send exactly one of `file` or `audio_url`. Optional fields: `format`, `idempotency_key`, and `callback`. The caller keeps its own mapping from `job_id` to any dashboard or call record.

If `callback` is set, the service POSTs the transcript to that URL as soon as the job is completed. The body matches `GET /jobs/{job_id}/result` and uses the `format` sent with the job. A failed callback does not fail the transcription; the result stays available from the job endpoints. Callback URLs must be public `http` or `https`, the same rule as recording URLs.

```json
{
  "job_id": "tr_123456",
  "status": "queued"
}
```

Poll `GET /jobs/{job_id}` until `status` is `completed`, `failed`, or `cancelled`. Then read `GET /jobs/{job_id}/result`. `DELETE /jobs/{job_id}` cancels a job that is still queued.

| Status | Meaning |
| --- | --- |
| `queued` | Waiting for the GPU |
| `processing` | Currently being transcribed |
| `completed` | Transcript is ready |
| `failed` | Processing encountered an error |
| `cancelled` | Job was cancelled before it started |

A status response looks like:

```json
{
  "job_id": "tr_123456",
  "status": "processing",
  "progress": 45,
  "created_at": "2026-12-28T08:00:00Z",
  "started_at": "2026-12-28T08:02:00Z",
  "completed_at": null,
  "error": null,
  "filename": "call.wav"
}
```

Leave `format` empty, or send `segments`, for the default result: `filename`, `language`, `segments` (`start`, `end`, `text`, `speaker`), and `transcript`. Send `format=paragraph` for one line per speaker turn:

```text
SPEAKER_01: Call recording is on. Hello. Hi. I'm great.
SPEAKER_00: We do window repairs and glass repairs.
```

Send the same `idempotency_key` again to get the original job instead of starting a second transcription of the same recording.

Recording URLs must be public and downloadable without a login. Loopback, private, and link-local addresses are rejected, including after a redirect. A signed link that downloads without a login can be sent as `audio_url`.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/transcribe" -F "file=@C:\path\call.wav"

curl.exe "http://127.0.0.1:8000/status"

curl.exe "http://127.0.0.1:8000/processor"

curl.exe "http://127.0.0.1:8000/jobs?status=queued"

curl.exe "http://127.0.0.1:8000/jobs/tr_JOB_ID"

curl.exe "http://127.0.0.1:8000/jobs/tr_JOB_ID/result"

curl.exe -X POST "http://127.0.0.1:8000/transcribe" -F "file=@C:\path\call.wav" -F "format=paragraph" -F "idempotency_key=call-123"

curl.exe -X POST "http://127.0.0.1:8000/transcribe" -F "file=@C:\path\call.wav" -F "format=paragraph" -F "callback=https://example.com/transcripts"
```

When `API_KEY` is set, send `Authorization: Bearer <API_KEY>` on every route except `/health`. A job can only be read or cancelled with the same key that created it. After a job is `completed`, `GET /jobs/{job_id}/result` reads the transcript from MongoDB.

## GPU defaults

Whisper `small`, English, device `cuda`, compute type `float16`, batch size 4, diarization model `pyannote/speaker-diarization-community-1`. One recording runs at a time (`MAX_CONCURRENT_TRANSCRIPTIONS=1`). Jobs, transcripts, and the server heartbeat are stored in MongoDB (`MONGODB_URI`, `MONGODB_USER`, `MONGODB_PASS`, `MONGODB_AUTH_SOURCE`, database `MONGODB_DB_NAME`). Queued audio is stored on disk or in S3 (`AUDIO_STORAGE`, `AUDIO_DIR`, or `AWS_S3_BUCKET_NAME`). `JOB_RETENTION_HOURS=168` deletes completed, failed, and cancelled jobs after 7 days. Set it to `0` to keep transcripts until you delete them.

Set `LANGUAGE=auto` to detect the language instead of assuming English.

## Fresh environment

WhisperX needs Python 3.10, 3.11, 3.12, or 3.13. It does not install on Python 3.14. On the laptop, `python` is 3.14, so create the environment with `py -3.12`. On the RunPod host, use Python 3.12. See `deploy-runpod.md`.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Use `.venv\Scripts\python.exe` for install, checks, and the server. That works in Command Prompt, PowerShell, and Git Bash. Activating the environment is optional, and `python` after a failed activation is still Python 3.14.

WhisperX 3.8 requires PyTorch 2.8. The default PyPI wheel for that version is CPU-only, so install the CUDA 12.8 build first. A newer NVIDIA driver can run that build. `torch.cuda.is_available()` should print `True`, and `torch.__version__` should end in `+cu128`, before the first real recording. Copy `.env.example` and keep `DEVICE=cuda`, `COMPUTE_TYPE=float16`, `BATCH_SIZE=4`, `WHISPER_MODEL=small`, and `LANGUAGE=en`. A value already in the shell or in `.env` wins over the example file. The laptop `.env` is not in git.

The Docker image is a GPU host (`Dockerfile`). It is not for the Nest API's Elastic Beanstalk hosts. Pass `HF_TOKEN` at run time, and start the container with GPU access. The image sets `DEVICE=cuda`, `COMPUTE_TYPE=float16`, `BATCH_SIZE=4`, `WHISPER_MODEL=small`, and `LANGUAGE=en`. The image stores downloaded models in `/models/huggingface` and queued audio in `/data/audio`. Mount those folders on persistent disk. Jobs and transcripts live in MongoDB, so they remain available when the GPU server is stopped. Use `AUDIO_STORAGE=s3` if queued recordings must survive replacing the GPU machine.

To install this service on the RunPod GPU server, follow `deploy-runpod.md`. After that install, a merge into `main` can deploy with GitHub Actions.

## Tests

These checks do not load models. Install `mongomock` in the virtual environment before running them:

```bat
.venv\Scripts\python.exe -m pip install mongomock
.venv\Scripts\python.exe -m unittest discover -s tests
```

## Not wired to the dashboard yet

This service is an external transcription API. It does not know about dashboard calls, students, or billing. A later Nest change can upload a recording or send a public URL, store the returned `job_id` on the call, poll until the transcript is ready, and save the result. Nest can keep BullMQ for orchestration and retries. This service already queues GPU work and treats a repeated `idempotency_key` as the same job, so a retry does not transcribe the recording twice. This folder must stay deployable on its own: do not import the Nest app from it.
