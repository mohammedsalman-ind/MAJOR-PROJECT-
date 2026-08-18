"""
Request/response models.

One shape decision worth stating: in mode=raw the temporal fields are OMITTED
rather than returned as nulls. On edited highlights the timeline is a fiction --
video minute 3 might be lap 8 and minute 4 lap 40 -- so slope, band and state are
not "unknown", they are not meaningful. A null invites a client to render a gap;
an absent field cannot be rendered at all.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Mode(str, Enum):
    raw = "raw"          # W only. Correct for edited/highlight footage.
    temporal = "temporal"  # W + state machine. Continuous footage only.


class JobState(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"
    cancelled = "cancelled"


# --------------------------------------------------------------------------
# health / model
# --------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    bundle_loaded: bool
    backbone_loaded: bool = Field(
        description="Loaded lazily on first inference; False here is normal at boot."
    )
    device: str
    detail: str | None = None


class ModelInfo(BaseModel):
    backbone: str
    head: str
    feature_dim: int
    crop_left_frac: float
    short_side: int
    n_train: int
    n_races: int
    trained_on_filtered_subset: bool
    performance: dict
    limitations: list[str]
    weather_head: dict | None = Field(
        None,
        description="The optional weather-aware two-stage head, or null if it is "
                    "not installed. It needs session weather (Rainfall, TrackTemp, "
                    "Humidity) so it can only serve dataset races -- an uploaded "
                    "clip has no session and always uses the single ridge head "
                    "whose figures are in `performance`.")


# --------------------------------------------------------------------------
# predictions
# --------------------------------------------------------------------------

class FramePrediction(BaseModel):
    video_time_s: float
    W_pred: float

    # temporal mode only
    W_smooth: float | None = None
    slope: float | None = None
    band: str | None = None
    state: str | None = None

    # frames-dir mode only, when the manifest carries ground truth
    W_true: float | None = None
    state_true: str | None = None
    file: str | None = Field(
        default=None,
        description="Frame filename, for GET /races/{tag}/frames/{file}. Absent "
                    "for uploaded video, whose frames are never persisted.",
    )
    quality: Literal["ok", "no_track", "audited_out", "unknown"] | None = Field(
        default=None,
        description="Whether this frame actually shows track surface. Frames "
                    "with no track (crowd, garage, graphics) are still SCORED "
                    "-- the model reads a grandstand as readily as tarmac -- so "
                    "the client should mark them rather than trust the number.",
    )


class Summary(BaseModel):
    n_frames: int
    duration_s: float
    interval_s: float
    W_mean: float
    W_min: float
    W_max: float
    state_counts: dict[str, int] | None = None
    mae_vs_truth: float | None = Field(
        default=None,
        description="Only set when ground truth was available. Not an honest "
                    "generalisation estimate if the race was in training.",
    )
    mae_vs_truth_track_only: float | None = Field(
        default=None,
        description="Error over frames that actually show track. Reported "
                    "alongside mae_vs_truth, never instead of it: scoring a "
                    "grandstand against the race's wholesale wet label measures "
                    "the labelling shortcut, not the model.",
    )
    frames_with_track: int | None = Field(
        default=None, description="Frames where track surface is actually visible.")
    frames_without_track: int | None = Field(
        default=None,
        description="Crowd / garage / graphics frames. Scored, but the score is "
                    "not about the track.",
    )
    contiguous_runs: int | None = Field(
        default=None,
        description="Number of unbroken sampling runs the clip was split into "
                    "before deriving slopes. >1 means the footage has gaps, and "
                    "no slope is claimed across them.",
    )
    clip_trend: dict | None = Field(
        default=None,
        description="Direction across the WHOLE clip (median of first third vs "
                    "last third), for footage too chopped to support a per-frame "
                    "slope. Not an instantaneous trend; do not present it as one.",
    )
    thresholds: dict[str, float] | None = Field(
        default=None,
        description="The state machine's own THRESH_DAMP / THRESH_WET. Served so "
                    "the client never hardcodes them: it had drifted to 0.25 for "
                    "damp and printed that as the value the backend switches on.",
    )


class Advice(BaseModel):
    """
    The tyre call. Computed in model/advice.py, never in the client -- the
    moment this logic lives in JavaScript the UI can disagree with the CLI
    about what the track is doing, with no way to tell which is wrong.
    """
    level: Literal["critical", "warning", "info", "stable"]
    headline: str
    detail: str
    tyre: Literal["wet", "intermediate", "slick"] | None = None


class PredictionResult(BaseModel):
    mode: Mode
    source: str
    summary: Summary
    frames: list[FramePrediction]
    advice: Advice | None = Field(
        default=None,
        description="Absent in raw mode: a tyre call needs a trend, and a trend "
                    "needs a real timeline, which edited footage does not have.",
    )
    warnings: list[str] = []
    frames_available: bool = Field(
        default=True,
        description="Whether GET /races/{tag}/frames/{file} can serve thumbnails. "
                    "False on a public deployment: the extracted JPEGs are F1 "
                    "broadcast stills and are not redistributed, so the analysis "
                    "runs from cached embeddings and the replay has no pictures.",
    )
    head: dict | None = Field(
        None,
        description="Which head produced these predictions and ITS OWN measured "
                    "error. The weather head only runs for dataset races; an "
                    "uploaded clip has no session, so quoting one head's accuracy "
                    "beside the other's output would be wrong.")


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

class JobCreated(BaseModel):
    job_id: str
    state: JobState


class JobStatus(BaseModel):
    job_id: str
    state: JobState
    stage: str | None = None
    processed: int = 0
    total: int = 0
    percent: float = 0.0
    created_at: float
    finished_at: float | None = None
    error: str | None = None


# --------------------------------------------------------------------------
# dataset / ground truth
# --------------------------------------------------------------------------

class RaceSummary(BaseModel):
    tag: str
    n_frames: int
    has_truth: bool
    states: dict[str, int]
    W_min: float | None = None
    W_max: float | None = None


class TruthPoint(BaseModel):
    video_time_s: float
    session_time_s: float | None = None
    W_smooth: float | None = None
    state: str | None = None
    band: str | None = None


class TruthSeries(BaseModel):
    tag: str
    n_points: int
    source: str
    points: list[TruthPoint]


class CompoundUsage(BaseModel):
    name: str
    lap_share: float
    stints: int
    median_stint_laps: float | None = None
    wet_weather: bool


class RaceTyres(BaseModel):
    """
    What the field ran, not what the model recommends.

    Nothing in this repo predicts a dry compound -- the wetness model only
    separates wet / intermediate / slick. And SOFT/MEDIUM/HARD are relative to
    each event's Pirelli nomination, so they are not comparable between circuits.
    """
    tag: str
    circuit: str
    peak_call: str | None = Field(
        None, description="wet/intermediate/slick implied by the TYRE-DERIVED W at "
                          "the wettest point, i.e. what ground truth says, not a "
                          "model prediction")
    peak_headline: str | None = None
    states_seen: str | None = None
    W_max: float | None = None
    total_laps: int
    slick_share: float | None = None
    wet_share: float | None = None
    unknown_share: float | None = None
    compounds: list[CompoundUsage] = []
    circuit_events: int
    circuit_races: list[str] = []
    circuit_wet_share_mean: float | None = None


class WeatherStat(BaseModel):
    min: float | None = None
    max: float | None = None
    mean: float | None = None


class WeatherPoint(BaseModel):
    session_time_s: float
    track_temp_c: float | None = None
    air_temp_c: float | None = None
    humidity_pct: float | None = None


class RaceWeather(BaseModel):
    """
    FastF1 session weather. SESSION-level on purpose -- see dataset.race_weather
    for why this is not served per frame.
    """
    tag: str
    available: bool
    n_points: int
    rainfall_frac: float | None = Field(
        None, description="fraction of session samples FastF1 flagged as raining")
    rained: bool | None = None
    track_temp_c: WeatherStat | None = None
    air_temp_c: WeatherStat | None = None
    humidity_pct: WeatherStat | None = None
    points: list[WeatherPoint] = []
