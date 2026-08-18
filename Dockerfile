# Weather Whiplash — one container, one origin.
#
# Stage 1 builds the React bundle, stage 2 serves it from the same FastAPI
# process that answers the API. That is why `api.js` drops its /api prefix
# outside dev: in here there is no second server to proxy to.
#
# What deliberately does NOT go in this image:
#
#   data/raw/          F1 broadcast video     (10.1 GB, copyrighted)
#   data/frames/       extracted stills       (147 MB, same footage)
#   data/rscd_sample/  RSCD images            (third-party licence)
#
# The app runs without them. `index.csv` is row-aligned to `features.npy` and
# carries video_time_s, W_smooth, state, file and session_time_s -- everything
# the manifest gave us except the pixels, and the pixels only ever existed to
# produce the vectors that are already in the file. The gallery answers from
# cached embeddings in milliseconds; only the frame thumbnails are absent, and
# the UI says so rather than showing broken images.

# ---------- stage 1: build the UI ----------
FROM node:20-slim AS ui

WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build


# ---------- stage 2: runtime ----------
FROM python:3.11-slim

# HF Spaces run as a non-root user and expect a writable HOME.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/app \
    HF_HOME=/app/.cache/huggingface \
    WW_EMBED_CACHE=/app/.cache/embeddings

WORKDIR /app

# CPU-only torch. The default index pulls the CUDA build, which is several GB
# of driver payload this image will never have a GPU to use.
COPY requirements.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Code
COPY backend/ backend/
COPY model/ model/
COPY scripts/ scripts/

# Data: labels and embeddings only. See the note at the top of this file.
COPY data/labels/ data/labels/
COPY data/features/facebook__dinov2-base/ data/features/facebook__dinov2-base/

# Built UI, served by FastAPI when backend/static/index.html exists.
COPY --from=ui /ui/dist backend/static

RUN mkdir -p /app/.cache/huggingface /app/.cache/embeddings /tmp/ww_uploads \
    && chmod -R 777 /app/.cache

EXPOSE 7860

# Single worker on purpose: the job queue is in-process, and a second worker
# would have its own copy of it, so a client could poll a job the other worker
# is running and be told it does not exist.
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
