FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Match this index to the NVIDIA driver on the host. WhisperX pins torch 2.8;
# installing the CUDA build first keeps that wheel when requirements install.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url ${TORCH_INDEX} \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV HF_HOME=/models/huggingface \
    AUDIO_STORAGE=local \
    AUDIO_DIR=/data/audio \
    MONGODB_DB_NAME=transcriber \
    WHISPER_MODEL=small \
    DEVICE=cuda \
    COMPUTE_TYPE=float16 \
    BATCH_SIZE=4 \
    LANGUAGE=en \
    MAX_CONCURRENT_TRANSCRIPTIONS=1 \
    PYTHONUNBUFFERED=1

VOLUME ["/models/huggingface", "/data/audio"]
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
