"""
Settings for the inference API.

Everything is overridable by environment variable so the same code runs on the
ARM laptop (CPU, no CUDA) and the GPU box without edits.

Note REPO_ROOT going onto sys.path: the backend reuses `model.temporal` and the
decode/embed helpers in `scripts/predict.py` rather than reimplementing them.
The state machine in particular MUST NOT be reimplemented -- the whole point of
temporal.py is that the label pipeline and the live pipeline run identical code.
"""

import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# scripts/ is not a package, so it goes on the path directly.
for p in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _env_float(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name, default):
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


class Settings:
    # --- model -------------------------------------------------------------
    model_path = Path(os.environ.get("WW_MODEL", REPO_ROOT / "model" / "w_head.joblib"))
    # Optional weather-aware two-stage head. Absent is fine; predict_w falls
    # back to the single ridge head above whenever weather is not supplied.
    weather_model_path = Path(os.environ.get(
        "WW_WEATHER_MODEL", REPO_ROOT / "model" / "w_head_weather.joblib"))
    device = os.environ.get("WW_DEVICE", "auto")          # auto | cpu | cuda
    batch_size = _env_int("WW_BATCH_SIZE", 32)

    # --- data --------------------------------------------------------------
    frames_dir = REPO_ROOT / "data" / "frames"
    labels_dir = REPO_ROOT / "data" / "labels"
    features_dir = REPO_ROOT / "data" / "features"

    # --- embedding cache ---------------------------------------------------
    # Embedding is the only slow step; everything after it is milliseconds.
    # Re-analysing the same input is the normal case in a demo, so the vectors
    # are cached on disk keyed by content + preprocessing contract.
    embed_cache_dir = Path(os.environ.get(
        "WW_EMBED_CACHE", REPO_ROOT / "data" / "features" / "_api_cache"))
    embed_cache_max_bytes = _env_int("WW_EMBED_CACHE_MB", 2048) * 1024 * 1024

    # --- inference ---------------------------------------------------------
    default_interval_s = _env_float("WW_INTERVAL", 1.0)
    min_interval_s = 0.1
    max_interval_s = 60.0

    # --- uploads -----------------------------------------------------------
    upload_dir = Path(os.environ.get("WW_UPLOAD_DIR", Path(tempfile.gettempdir()) / "ww_uploads"))
    max_upload_bytes = _env_int("WW_MAX_UPLOAD_MB", 600) * 1024 * 1024
    allowed_suffixes = {".mp4", ".mkv", ".mov", ".webm", ".avi"}

    # --- jobs --------------------------------------------------------------
    job_ttl_s = _env_int("WW_JOB_TTL", 3600)
    max_concurrent_jobs = 1        # torch on CPU: serialise, do not thrash

    # --- api ---------------------------------------------------------------
    _default_cors = "*,https://weather-whiplash.vercel.app,https://weatherwhiplash.vercel.app,http://localhost:5173,http://localhost:3000"
    cors_origins = [
        o.strip() for o in os.environ.get(
            "WW_CORS", _default_cors,
        ).split(",") if o.strip()
    ]




settings = Settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Honest performance figures.
#
# These are NOT read from the model bundle. bundle["cv_mae"] is 0.1692, measured
# on the shot-filtered subset the head was trained on (shot_filtered=True,
# n_train=4991) -- i.e. scored only on frames with clearly visible track, which
# is an easier problem than what the API is actually handed. Reporting it would
# overstate accuracy on arbitrary broadcast frames.
#
# Verified 2026-08-09 from facebook__dinov2-base/oof_predictions_unfiltered.csv,
# race-grouped 5-fold, n=5657 across 41 races. (Was n=5682 / MAE 0.1720 before the
# 2021 Belgian audit dropped 25 frames that show no road surface -- see
# data/labels/audit_2021_Belgian_R.csv.)
# ---------------------------------------------------------------------------
PERFORMANCE = {
    "mae": 0.1677,
    "r2": 0.3157,
    "n_frames": 5657,
    "n_races": 41,
    "grouping": "race",
    "baseline_predict_zero_mae": 0.2186,
    "baseline_predict_mean_mae": 0.2408,
    "note": (
        "Unfiltered out-of-fold, race-grouped. The bundle's own cv_mae of 0.1692 "
        "is the shot-filtered figure and is optimistic; this is the honest one."
    ),
}

LIMITATIONS = [
    "Effectively blind to the wet end: MAE 0.539 on `wet` frames, predicting "
    "0.428 against a true 0.967. Worse than a constant 0.5 would be.",
    "157 of the training `wet` frames come from 4 races, and 85 of those from "
    "2021 Belgian alone, which was labelled wholesale rather than per-frame. That "
    "label was audited 2026-08-09: W=1.0 is correct, but 25 frames showing no road "
    "surface were dropped.",
    "Labels measure tyre choice, not water. Where the field gambles on the wrong "
    "compound the label is wrong in a biased way.",
    "State output is meaningless on edited highlights -- the timeline is cuts, so "
    "the slope is fiction. Use mode=raw for those.",
    "The full chain has never been validated end to end against a real race.",
]
