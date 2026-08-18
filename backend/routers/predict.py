"""
Inference endpoints.

Video goes through a job because it is slow. A frames directory can be scored
synchronously when it is small, but it uses the same job machinery past a
threshold rather than having two code paths that can disagree.
"""

import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.config import settings
from backend.schemas import JobCreated, JobState, JobStatus, Mode, PredictionResult
from backend.services import inference
from backend.services.jobs import store
from backend.services.model import registry

router = APIRouter(prefix="/predict", tags=["predict"])

CHUNK = 1024 * 1024


def _check_interval(v: float) -> float:
    if not (settings.min_interval_s <= v <= settings.max_interval_s):
        raise HTTPException(
            422,
            f"interval must be between {settings.min_interval_s} and "
            f"{settings.max_interval_s} seconds",
        )
    return v


def _require_model():
    if not registry.bundle_loaded:
        raise HTTPException(503, "model bundle not loaded")


async def _save_upload(f: UploadFile) -> Path:
    """
    Stream to disk. Videos here run ~250 MB; buffering one in memory per request
    is how a service falls over under the second concurrent upload.
    """
    suffix = Path(f.filename or "").suffix.lower()
    if suffix not in settings.allowed_suffixes:
        raise HTTPException(
            415,
            f"unsupported file type {suffix!r}; expected one of "
            f"{sorted(settings.allowed_suffixes)}",
        )

    dest = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    try:
        with dest.open("wb") as out:
            while chunk := await f.read(CHUNK):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        413,
                        f"file exceeds {settings.max_upload_bytes // (1024*1024)} MB",
                    )
                out.write(chunk)
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    if size == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "uploaded file is empty")
    return dest


@router.post("/video", response_model=JobCreated, status_code=202)
async def predict_video(
    file: UploadFile = File(..., description="broadcast video"),
    interval: float = Form(settings.default_interval_s),
    mode: Mode = Form(Mode.raw),
):
    """
    Upload a video and start an analysis job.

    Defaults to mode=raw deliberately. Most F1 footage that exists is edited
    highlights, where the timeline is cuts and the state machine's slope is
    meaningless. Opting IN to temporal is the safe default; opting out is not.
    """
    _require_model()
    _check_interval(interval)
    path = await _save_upload(file)

    def work(progress):
        return inference.analyze_video(path, interval, mode.value, progress)

    job = store.submit(work, cleanup=lambda: path.unlink(missing_ok=True))
    return JobCreated(job_id=job.id, state=JobState(job.state))


@router.post("/frames/{tag}", response_model=JobCreated, status_code=202)
def predict_frames(tag: str, mode: Mode = Mode.raw):
    """Score an already-extracted race directory, e.g. `2019_German_R`."""
    _require_model()
    # A race is analysable if its JPEGs are here OR its vectors are in the
    # cached index. A public deployment has only the latter.
    from backend.services.inference import _race_from_feature_cache
    if not (settings.frames_dir / tag / "manifest.csv").exists():
        if _race_from_feature_cache(tag) is None:
            raise HTTPException(404, f"no data for race {tag!r}")

    def work(progress):
        return inference.analyze_frames_dir(tag, mode.value, progress)

    job = store.submit(work)
    return JobCreated(job_id=job.id, state=JobState(job.state))


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

jobs_router = APIRouter(prefix="/jobs", tags=["jobs"])


@jobs_router.get("/{job_id}", response_model=JobStatus)
def job_status(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job (it may have expired)")
    return JobStatus(**job.status())


@jobs_router.get("/{job_id}/result", response_model=PredictionResult)
def job_result(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job (it may have expired)")
    if job.state == "failed":
        raise HTTPException(500, job.error or "job failed")
    if job.state == "cancelled":
        raise HTTPException(409, "job was cancelled")
    if job.state != "done":
        # 409 rather than 404: the job exists, it is just not finished. Poll
        # /jobs/{id} for progress.
        raise HTTPException(409, f"job is {job.state}; not ready")
    return PredictionResult(**job.result)


@jobs_router.post("/{job_id}/cancel", status_code=202)
def job_cancel(job_id: str):
    """
    Ask a running job to stop.

    Cooperative: the worker checks at its next progress checkpoint (once per
    embedding batch), so this returns 202 rather than 204 -- the job is not
    necessarily stopped yet when you get the response.
    """
    if not store.cancel(job_id):
        raise HTTPException(404, "unknown job")
    return {"job_id": job_id, "state": "cancelling"}


@jobs_router.delete("/{job_id}", status_code=204)
def job_delete(job_id: str):
    """Cancel if still running, then forget the job."""
    if not store.delete(job_id):
        raise HTTPException(404, "unknown job")
