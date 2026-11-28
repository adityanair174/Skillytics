# GPU worker image: the same pipeline as Dockerfile, on the CUDA build of PyTorch, defaulting to the
# GPU compute profile (traced, batched detectors and the identity model on the GPU).
# Build from the repo root:  docker build -f deploy/gpu/Dockerfile -t skillytics-gpu product_pipeline
# Run:  docker run --gpus all -v <data>:/data skillytics-gpu --left-video /data/left.mp4 ...
# Pass --compute-profile standard to get the validated default path on the same image.
# The cloud build (deploy/aws/autoscale) passes its own copy of this base image in ECR.
ARG BASE_IMAGE=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
FROM ${BASE_IMAGE}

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
# Keep the image's CUDA build of torch, and cv2 at 4.10 (supervision and trackers pull the
# unpinned opencv-python, which would otherwise install the newest cv2 over the pinned headless one).
RUN pip install --no-cache-dir -U pip \
    && pip freeze | grep -iE '^(torch|torchvision)==' > /tmp/constraints.txt \
    && echo "opencv-python==4.10.0.84" >> /tmp/constraints.txt \
    && pip install --no-cache-dir -r requirements.txt -c /tmp/constraints.txt

COPY src ./src
COPY configs ./configs
COPY calibration ./calibration
COPY scripts ./scripts

ENV PYTHONPATH=/app/src
ENTRYPOINT ["python", "-m", "product_pipeline.run_game", "--compute-profile", "gpu"]
