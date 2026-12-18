FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Match this index to the NVIDIA driver on the host. Pip's default
# only-if-needed strategy keeps this CUDA build when WhisperX asks for torch.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url ${TORCH_INDEX} \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV HF_HOME=/models/huggingface \
    DEVICE=cuda \
    COMPUTE_TYPE=float16 \
    PYTHONUNBUFFERED=1

VOLUME ["/models/huggingface"]
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
