FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -U pip && pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY configs ./configs
COPY calibration ./calibration
COPY scripts ./scripts

ENV PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "product_pipeline.run_game"]
