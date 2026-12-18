FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# CPU wheels. WhisperX pins torch 2.8; installing these first keeps the
# PyPI CPU build when the requirements install runs.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV HF_HOME=/models/huggingface \
    WHISPER_MODEL=small \
    DEVICE=cpu \
    COMPUTE_TYPE=float32 \
    CPU_THREADS=8 \
    PYTHONUNBUFFERED=1

VOLUME ["/models/huggingface"]
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
