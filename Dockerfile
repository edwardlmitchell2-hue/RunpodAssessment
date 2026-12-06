# syntax=docker/dockerfile:1.7
# Primary build: model weights baked into the image.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# FLUX.1-dev is gated. The token is a build secret, so it is never stored in a layer.
# The single-file checkpoints are skipped: diffusers uses the subfolder weights.
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python -c "from huggingface_hub import snapshot_download; \
snapshot_download('black-forest-labs/FLUX.1-dev', local_dir='/models/flux1-dev', \
ignore_patterns=['flux1-dev.safetensors', 'ae.safetensors', '*.jpg', '*.png'])" \
    && rm -rf /models/flux1-dev/.cache

COPY handler.py .
ENV HF_HUB_OFFLINE=1
CMD ["python", "-u", "handler.py"]
