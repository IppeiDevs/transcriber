# Deploy the transcriber on RunPod

The pod has an NVIDIA GPU. WhisperX, the speaker model, and this app are not on the image. Install them on the pod and run Whisper `small` on `cuda` with `float16`. The Nest API does not send recordings here yet. This guide gets the service running so a recording can be uploaded from your own machine.

The pod charges while it is running. Stopping it stops the hourly GPU charge. A volume disk keeps models across restarts.

Use a GPU template with a current NVIDIA driver, Python 3.12, and at least 30 GiB of disk. Expose HTTP port 8000.

## 1. Open a shell on the pod

In the RunPod console, open the pod and start a web terminal or SSH session.

## 2. Confirm the GPU, then install ffmpeg

```bash
nvidia-smi
df -h /
python3.12 --version
ffmpeg -version
```

`nvidia-smi` should show the GPU. `df` should show at least 30 GiB free. The PyTorch download is about 3.5 GiB, and the models need several more. If `ffmpeg` is missing:

```bash
apt-get update
apt-get install -y ffmpeg git python3.12 python3.12-venv python3-pip
ffmpeg -version
```

The app refuses to start without `ffmpeg`.

## 3. Copy the code from your PC

Do not copy the Windows `.venv` folder. On your PC, in PowerShell:

```powershell
cd C:\Users\barba\OneDrive\Documents\Ippei\ippei-dashboard\transcriber
tar --exclude=.venv --exclude=.env --exclude=__pycache__ -czf $env:TEMP\transcriber-src.tgz .
scp -P YOUR_SSH_PORT $env:TEMP\transcriber-src.tgz root@YOUR_POD_HOST:/root/
```

Use the SSH host and port from the pod details page.

On the pod:

```bash
mkdir -p /workspace/transcriber
tar -xzf /root/transcriber-src.tgz -C /workspace/transcriber
cd /workspace/transcriber
```

## 4. Install PyTorch and WhisperX

WhisperX needs PyTorch 2.8. Install the CUDA 12.8 wheel first. A normal PyTorch install pulls a CPU-only build, and the GPU then sits idle.

```bash
cd /workspace/transcriber
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The last line must print `2.8.0+cu128` and `True`.

## 5. Put the Hugging Face token on the server

On huggingface.co, open `pyannote/speaker-diarization-community-1` and accept its terms. Create a read token.

On the pod:

```bash
cd /workspace/transcriber
cp .env.example .env
nano .env
```

Set `HF_TOKEN` to that token. `.env.example` already sets `DEVICE=cuda`, `COMPUTE_TYPE=float16`, `BATCH_SIZE=4`, `WHISPER_MODEL=small`, and `LANGUAGE=en`. Leave those in place. Set `MONGODB_URI`, `MONGODB_USER`, `MONGODB_PASS`, `MONGODB_AUTH_SOURCE`, and `MONGODB_DB_NAME` for the transcriber cluster, and allow this pod's IP in Atlas network access. Jobs, transcripts, and the server heartbeat are stored there, so they remain after the pod is stopped. Finished jobs older than 7 days are deleted automatically (`JOB_RETENTION_HOURS=168`). Queued recordings are stored on the pod disk under `AUDIO_DIR`, or in S3 when `AUDIO_STORAGE=s3`. Put `AUDIO_DIR` on the volume disk if queued files must survive a pod restart. Set a long random `API_KEY` before the public RunPod URL can reach the port. Keep the token on the server. Do not commit `.env`. If the pod environment already sets `HF_TOKEN`, `API_KEY`, and the MongoDB variables, those OS values are used first and `.env` is optional.

## 6. Start it once and watch the first download

```bash
cd /workspace/transcriber
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The first start downloads Whisper and the speaker model. That can take several minutes. Wait until the log says the diarization model loaded and Uvicorn reports application startup complete. Leave this terminal open.

## 7. Open the docs page

Use the pod's HTTP proxy URL for port 8000, then open `/docs` and upload a short recording to `POST /transcribe`. The response is a `job_id`. Poll `GET /jobs/{job_id}` until the status is `completed`, then read `GET /jobs/{job_id}/result`. A finished result has `segments` and a `speaker` on those segments.

When `API_KEY` is set, send `Authorization: Bearer <API_KEY>` on every route except `/health`. `GET /health` and `GET /status` include `available_storage_gb` and `available_storage_bytes` for the disk that holds queued recordings.

## 8. Leave it running after you disconnect

After that test works, stop the manual process with Ctrl+C and keep the process running with a restart loop or the pod's start command:

```bash
cd /workspace/transcriber
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Store models on the volume disk so a pod restart does not download them again. Set `HF_HOME` to that volume path if the default home directory is not on the volume.

When a queued recording finishes on the GPU, the install is done. A later Nest change can send recordings here, poll the job, and store the transcript on the call.

## Deploy without hanging a job

Pause the processor first. The current transcription finishes. Queued jobs stay in MongoDB.

```bash
curl -X POST "http://127.0.0.1:8000/processor/pause" -H "Authorization: Bearer $API_KEY"
curl "http://127.0.0.1:8000/processor" -H "Authorization: Bearer $API_KEY"
```

Wait until `ready_to_deploy` is true. Then stop uvicorn, copy the new code, and start the server again. The pause flag is stored in MongoDB, so the new process stays paused. Resume the queue after startup:

```bash
curl -X POST "http://127.0.0.1:8000/processor/resume" -H "Authorization: Bearer $API_KEY"
```

If `API_KEY` is empty, omit the Authorization header. You can also set `processor_mode` to `paused` or `running` on this server's `server_status` document. Keep `TRANSCRIBER_SERVER_ID` the same across deploys so the new process reads that same document.

## GitHub Actions deploy

Pushes to `main` run `.github/workflows/deploy-main.yml`. Pull requests into `main` run the unit tests only. After tests pass, the deploy job pauses the processor, waits until `ready_to_deploy` is true, copies this repo to `/workspace/transcriber` over SSH, restarts uvicorn, and resumes the queue.

Store these repository secrets:

- `RUNPOD_SSH_KEY`
- `RUNPOD_AUTH_TOKEN`
- `RUNPOD_ID`
- `RUNPOD_USER`

`RUNPOD_AUTH_TOKEN` is a RunPod API key. `RUNPOD_ID` is the pod id. Before SSH, the workflow calls `GET https://api.runpod.io/v2/pods/$RUNPOD_ID` and reads `ssh.direct.host`, `ssh.direct.port`, and `ssh.direct.username`. It also checks `runtime.ports` for the `tcp` mapping whose private port is `22`, and uses that public IP and port. HTTP ports use a different address and are ignored. `RUNPOD_USER` is only a fallback if the API username is empty. `RUNPOD_SSH_KEY` is the private key.

Do not use the basic SSH proxy `ssh.runpod.io`. Deploy needs `ssh.direct` from the API, which is the public IP and mapped `22/tcp` port. If the deploy log says `Your SSH client doesn't support PTY`, the pod is only reachable through the proxy.

The pod needs a public IP, TCP port 22 exposed, and the SSH daemon running. Keep `/workspace/transcriber/.venv` on the server. GitHub Actions connects with true SSH, so the deploy script loads pod environment variables from `/etc/rp_environment` and `/proc/1/environ` before it reads `API_KEY` or starts uvicorn. `.env` still fills any missing values. The workflow does not copy `.env` and does not reinstall PyTorch. It also skips `pip install` when `requirements.txt` is unchanged and the existing packages still import. After pip, it checks that CUDA PyTorch is still installed. The first CI deploy expects the manual install in this guide to already be done, with the new `/processor` API running. Set `TRANSCRIBER_SERVER_ID` to a stable value such as `runpod-transcriber` so a new pod hostname does not lose the pause flag.
