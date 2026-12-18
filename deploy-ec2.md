# Deploy the transcriber on EC2

The server has 8 vCPUs and no GPU. Python 3.12 is on the image. WhisperX, the speaker model, and this app are not. Install them on the instance and run Whisper `small` on CPU with `float32`. A recording takes about 2 minutes. The Nest API does not send recordings here yet. This guide gets the service running so a recording can be uploaded from your own machine.

The instance charges while it is running. Stopping it stops the hourly charge. The root disk keeps its charge.

Current host:

| | |
| --- | --- |
| Instance | `i-00cb849d1575f878b` |
| Type | `g6.2xlarge` |
| Image | Deep Learning Base AMI with Single CUDA (Amazon Linux 2023) 20261211 |
| AMI | `ami-0fb109369e91ab408` |
| Login user | `ec2-user` |
| App directory | `/opt/transcriber` |

The app on this branch does not use a GPU. Keep `DEVICE=cpu` and `COMPUTE_TYPE=float32` in `.env` even if the instance image includes a GPU driver.

## 1. Open a shell on the instance

In the EC2 console, select the instance, choose **Connect**, then **Session Manager**, then **Connect**.

If Session Manager says you are not authorized, use the **SSH client** tab on that same page. It shows the `ssh` command and the key file chosen at launch.

## 2. Confirm the CPUs, then install ffmpeg

```bash
nproc
df -h /
python3.12 --version
sudo dnf install -y git python3.12 python3.12-pip tar
sudo dnf install -y spal-release
sudo dnf install -y ffmpeg-free
ffmpeg -version
```

`nproc` should print `8`. `df` should show at least 30 GiB free. The CPU PyTorch wheels are smaller than a CUDA build, and the models still need several GiB. `ffmpeg` must print a version. The app refuses to start without it.

## 3. Copy the code from your PC

Do not copy the Windows `.venv` folder. Pack the `ec2-cpu` branch. On your PC, in PowerShell:

```powershell
cd C:\Users\barba\OneDrive\Documents\Ippei\ippei-dashboard\transcriber
tar --exclude=.venv --exclude=.env --exclude=__pycache__ -czf $env:TEMP\transcriber-src.tgz .
scp -i C:\path\to\your-key.pem $env:TEMP\transcriber-src.tgz ec2-user@YOUR_PUBLIC_DNS:/home/ec2-user/
```

Use the public DNS from the instance details page. If that address is blank, the instance has no public address and this copy will not work. Stay on Session Manager and use another way to get the archive onto the machine.

On the instance:

```bash
sudo mkdir -p /opt/transcriber
sudo chown ec2-user:ec2-user /opt/transcriber
tar -xzf /home/ec2-user/transcriber-src.tgz -C /opt/transcriber
cd /opt/transcriber
```

## 4. Install PyTorch and WhisperX

WhisperX needs PyTorch 2.8. This host has no GPU, so install the CPU wheels from PyPI. Do not pass a CUDA index.

```bash
cd /opt/transcriber
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The last line must print `2.8.0` and `False`.

## 5. Put the Hugging Face token on the server

On huggingface.co, open `pyannote/speaker-diarization-community-1` and accept its terms. Create a read token.

On the instance:

```bash
cd /opt/transcriber
cp .env.example .env
nano .env
```

Set `HF_TOKEN` to that token. `.env.example` already sets `DEVICE=cpu`, `COMPUTE_TYPE=float32`, `CPU_THREADS=8`, and `WHISPER_MODEL=small`. Leave those in place. Transcription still works when the local generate API is not running; `summary` stays empty and `summary_error` is set. Leave `API_KEY` empty while only you can reach the port. Keep the token on the server. Do not commit `.env`.

## 6. Start it once and watch the first download

```bash
cd /opt/transcriber
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The first start downloads Whisper and the speaker model. That can take several minutes. Wait until the log says the diarization model loaded and Uvicorn reports application startup complete. Leave this terminal open.

## 7. Open the docs page from your PC

The server listens only on the instance. Do not add port 8000 to the security group.

On your PC, in a second terminal, with the AWS CLI logged in:

```powershell
aws ssm start-session --target i-00cb849d1575f878b --document-name AWS-StartPortForwardingSession --parameters "portNumber=8000,localPortNumber=8000"
```

Open http://127.0.0.1:8000/docs and upload a short recording. A finished response has `segments` and a `speaker` on those segments. `summary` is the generate API's answer text when that API is running at `OLLAMA_BASE_URL`.

## 8. Leave it running after you disconnect

After that test works, stop the manual process with Ctrl+C and install a service:

```bash
sudo tee /etc/systemd/system/transcriber.service >/dev/null <<'EOF'
[Unit]
Description=Ippei transcriber
After=network.target

[Service]
User=ec2-user
WorkingDirectory=/opt/transcriber
ExecStart=/opt/transcriber/.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now transcriber
sudo systemctl status transcriber
```

Models download into the `ec2-user` home directory on the root disk. That disk survives a stop. The 450 GB drive that came with the instance is wiped when the instance stops. Leave the models on the root disk.

When `status` says active, the install is done. A later Nest change can send recordings here and store the transcript on the call.
