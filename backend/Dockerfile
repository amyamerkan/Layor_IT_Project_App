FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DEVICE=cpu \
    STORAGE_BACKEND=local \
    STORAGE_DIR=/app/storage \
    WORK_DIR=/tmp/layor_jobs \
    MODEL_CACHE_DIR=/home/layor/.cache/layor/models

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --home-dir /home/layor --uid 10001 layor \
    && mkdir -p /app/storage /app/checkpoints /tmp/layor_jobs /home/layor/.cache/layor/models \
    && chown -R layor:layor /app/storage /tmp/layor_jobs /home/layor/.cache

COPY requirements.txt ./
# Avoid installing CUDA runtime libraries into the CPU container.
RUN if [ "$(uname -m)" = "x86_64" ]; then \
      python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu; \
    else \
      python -m pip install torch==2.5.1 torchaudio==2.5.1; \
    fi \
    && python -m pip install -r requirements.txt

COPY app ./app
COPY audio_sep ./audio_sep
USER layor
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD python -c "import json,urllib.request; data=json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)); raise SystemExit(0 if data.get('ready') else 1)"
# One worker keeps local job-state transitions consistent.
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
