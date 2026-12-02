# Malumetrix edge inference: serves the models Fleet deploys, next to the edge agent.
# CI publishes, with the hub's release tag:
#   tannousgeagea/perceptra-edge-inference:<tag>       CPU (x86-64)
#   tannousgeagea/perceptra-edge-inference:<tag>-gpu   NVIDIA GPU (CUDA 12, x86-64)
# Build it yourself:
#   docker build -t malumetrix-edge-inference edge-inference/
#   docker build -t malumetrix-edge-inference:gpu --build-arg VARIANT=gpu edge-inference/
# See docker-compose.yml here for running it with the agent.
FROM python:3.11-slim

ARG VARIANT=cpu
# onnxruntime-gpu 1.26.0 is the newest built for CUDA 12 (1.28+ need CUDA 13). The [cuda,cudnn]
# extras bring the CUDA libraries as pip wheels, so no CUDA base image is needed.
ARG ORT_CPU="onnxruntime==1.26.0"
ARG ORT_GPU="onnxruntime-gpu[cuda,cudnn]==1.26.0"

RUN useradd --system --uid 10002 inferencer
WORKDIR /opt/malumetrix-infer
COPY pyproject.toml README.md ./
COPY malumetrix_infer ./malumetrix_infer
RUN pip install --no-cache-dir . "$( [ "$VARIANT" = gpu ] && echo "$ORT_GPU" || echo "$ORT_CPU" )" \
    && rm -rf /root/.cache

USER inferencer
ENV MALUMETRIX_DATA_DIR=/var/lib/malumetrix PYTHONUNBUFFERED=1 INFER_DEVICE=auto

ARG AGENT_VERSION=""
ENV MALUMETRIX_INFER_VERSION=${AGENT_VERSION}
LABEL org.opencontainers.image.title="Malumetrix edge inference" \
      org.opencontainers.image.version="${AGENT_VERSION}"
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/v1/healthz', timeout=4)"
ENTRYPOINT ["malumetrix-infer"]
