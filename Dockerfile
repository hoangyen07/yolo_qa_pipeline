FROM python:3.13.14-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# Libraries that OpenCV loads at import
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Installed before the code is copied, so code changes do not reinstall them.
# PyTorch comes from its CPU index: the default Linux build includes CUDA.
COPY requirements.txt .
RUN grep -E '^torch(vision)?==' requirements.txt > /tmp/torch.txt \
    && pip install -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt \
    && pip check

ENV PERFORMANCE_CONFIG=configs/performance_thresholds_docker.json \
    PYTEST_ADDOPTS="-p no:cacheprovider"

# Reports are written here; mount a folder to keep them
RUN useradd --create-home tester \
    && mkdir -p reports \
    && chown tester reports

# Last, because it changes most often: every layer above stays cached
COPY . .
USER tester

ENTRYPOINT ["./run_tests.sh"]
CMD ["smoke"]
