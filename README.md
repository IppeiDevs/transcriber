# Transcriber

Python service that turns a phone recording into a speaker-labeled transcript and a short summary. It is a separate process from the Nest API. The dashboard still owns calls, students, and billing. This process only reads audio.

The transcription path follows the working sample in `reference/whisperx-api`. The speaker model stays loaded. The transcription model is loaded for one recording, then released before speakers are assigned.

This branch is the EC2 server. That machine has 8 vCPUs and no GPU. Transcription uses Whisper `small` on `cpu` with `float32`, and PyTorch plus the Whisper runtime each use 8 threads. A recording takes about 2 minutes. The laptop GPU snapshot is the `v1` tag. The Nest API hosts are not this machine.

## Run it

Start the server with the virtual environment's Python. On this PC, `python` is 3.14 and does not have WhisperX. Command Prompt has no `source` command, so do not activate a shell first.

```bat
cd C:\Users\barba\OneDrive\Documents\Ippei\ippei-dashboard\transcriber
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Create `.venv` first if that folder is missing. See Fresh environment. Copy `.env.example` to `.env` before the first start.

`ffmpeg` must be on `PATH`. The diarization model requires a Hugging Face token whose account has accepted `pyannote/speaker-diarization-community-1`. Put that token in `HF_TOKEN` when the Hugging Face CLI is not already logged in.

Summaries are requested from the local generate API after the transcript is ready. Transcription still returns when that API is down, and `summary_error` says the summary could not be created.

Open http://127.0.0.1:8000/docs and upload a recording there.

## Endpoints

`GET /health` is open even when `API_KEY` is set. It does not respond while a recording is on the GPU, because that work runs on the process thread. Use one uvicorn worker.

`POST /transcribe` accepts a multipart field named `file` and an optional `format`. Leave `format` empty, or send `segments`, for the default: `filename`, `language`, and `segments` (`start`, `end`, `text`, `speaker`). Send `format=paragraph` for the same recording as one line per speaker turn. That response is `filename`, `language`, and `transcript`:

```text
SPEAKER_01: Call recording is on. Hello. Hi. I'm great.
SPEAKER_00: We do window repairs and glass repairs.
```

`POST /v1/calls/process` accepts multipart form fields. Send exactly one of `file` or `audio_url`.

| Field | Required | Purpose |
| --- | --- | --- |
| `file` | one of file or URL | The recording |
| `audio_url` | one of file or URL | `http` or `https` URL the service can download |
| `audio_username`, `audio_password` | no | Basic auth for that URL, both or neither |
| `call_id` | no | Echoed back so the caller can match the result |
| `context` | no | Short note, such as the business name, passed into the summary |
| `summarize` | no | `true` or `false`. Defaults to true. `false` transcribes only and does not call the summarizer |

Recording URLs must be public. Loopback, private, and link-local addresses are rejected, including after a redirect. A provider recording that sits behind an account login can send that login as the username and password. A signed link that downloads without a login can be sent as `audio_url` alone.

```powershell
curl.exe -X POST "http://127.0.0.1:8000/transcribe" -F "file=@C:\path\call.wav"

curl.exe -X POST "http://127.0.0.1:8000/transcribe" -F "file=@C:\path\call.wav" -F "format=paragraph"

curl.exe -X POST "http://127.0.0.1:8000/v1/calls/process" -F "file=@C:\path\call.wav" -F "context=Leak detection" -F "call_id=call-123"

curl.exe -X POST "http://127.0.0.1:8000/v1/calls/process" -F "file=@C:\path\call.wav" -F "summarize=false"
```

When `API_KEY` is set, send `Authorization: Bearer <API_KEY>` on both POST routes.

The process response adds `call_id`, `duration_seconds`, `speakers`, `transcript`, `summary`, and `summary_error`. A failed summary does not drop the transcript: `summary` is null and `summary_error` is set.

`summary` is the answer text only. Timing, token ids, and any reasoning trace from the generate API are dropped.

## Summary model

After the transcript is ready, the service POSTs to `OLLAMA_BASE_URL` + `/api/generate` with `stream` set to false. The default URL is `http://127.0.0.1:11434` and the default model is `qwen3:4b`. The body matches:

```json
{
  "model": "qwen3:4b",
  "prompt": "Summarize this phone call...",
  "stream": false
}
```

The prompt is the summary instruction plus the transcript. A `context` field on the process request is included when the caller sends one. The HTTP response from this service puts that generate call's `response` string in `summary`.

Long transcripts are clipped from the middle so the start and the end of the call are both sent. The cap is `SUMMARY_INPUT_CHARS` (48000).

## Server defaults

Whisper `small`, English, device `cpu`, compute type `float32`, `CPU_THREADS=8`, batch size 4, diarization model `pyannote/speaker-diarization-community-1`. One recording runs at a time. On the 8 vCPU server a call takes about 2 minutes, and the HTTP request stays open until it finishes.

`float16` does not run on CPU. Leave `COMPUTE_TYPE=float32`.

Set `LANGUAGE=auto` to detect the language instead of assuming English.

## Fresh environment

WhisperX needs Python 3.10, 3.11, 3.12, or 3.13. It does not install on Python 3.14. On the laptop, `python` is 3.14, so create the environment with `py -3.12`. On the EC2 host, `python3.12` is already there. See `deploy-ec2.md`.

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Use `.venv\Scripts\python.exe` for install, checks, and the server. That works in Command Prompt, PowerShell, and Git Bash. Activating the environment is optional, and `python` after a failed activation is still Python 3.14.

WhisperX 3.8 requires PyTorch 2.8. Install the default CPU wheels from PyPI, with no CUDA index. `torch.cuda.is_available()` prints `False`. Copy `.env.example` and keep `DEVICE=cpu`, `COMPUTE_TYPE=float32`, and `CPU_THREADS=8`. A value already in the shell or in `.env` wins over the example file. The laptop `.env` is not in git.

The Docker image is the CPU server (`Dockerfile`). It is not for the Nest API's Elastic Beanstalk hosts. Pass `HF_TOKEN` at run time. The image sets `DEVICE=cpu`, `COMPUTE_TYPE=float32`, and `CPU_THREADS=8`. The generate API has to be reachable at `OLLAMA_BASE_URL` from this process; `127.0.0.1` inside the container is not the host machine. The image stores downloaded models in `/models/huggingface`.

To install this service on the Amazon Linux GPU instance, follow `deploy-ec2.md`.

## Tests

These checks do not load models:

```bat
.venv\Scripts\python.exe -m unittest tests.test_units
```

## Not wired to the dashboard yet

Call logs still store `recording_url` only. A later Nest change can send that recording here and save the transcript and summary on the call. This folder must stay deployable on its own: do not import the Nest app from it.
