"""
Serving the existing labelled dataset.

No model involved -- this is CSV reads. It exists because the interesting view is
predicted W against tyre-derived W for a race that already has ground truth, and
that comparison is the single most legible thing this project produces.

Two label sources, and they are not interchangeable:

  frames/<tag>/manifest.csv   per-FRAME truth, on the video clock. Aligned to the
                              footage, so it lines up with predictions.
  labels/labels_<tag>.csv     per-5s truth, on the SESSION clock, for the whole
                              race including footage the highlight never shows.

The manifest is what a prediction overlay wants. The label CSV is the full race.
"""

import numpy as np
import pandas as pd

from backend.config import settings


def _safe(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else round(f, 4)


def list_races() -> list[dict]:
    """
    Every extracted race, with what truth it carries.

    Deliberately NOT cached. It reads ~41 small CSVs, which is cheap, and a cache
    here goes stale the moment a race is re-extracted -- returning a race list
    that silently disagrees with what /predict/frames will accept.
    """
    out = []
    if not settings.frames_dir.exists():
        # No extracted frames. Normal for a public deployment -- the JPEGs are
        # F1 broadcast stills and are not redistributed -- so fall back to the
        # cached index, which carries the same per-frame columns without them.
        return _races_from_feature_index()
    for d in sorted(settings.frames_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        man = d / "manifest.csv"
        if not man.exists():
            continue
        try:
            m = pd.read_csv(man)
        except Exception:
            continue
        states = (m["state"].value_counts().to_dict()
                  if "state" in m else {})
        w = m["W_smooth"] if "W_smooth" in m else None
        out.append({
            "tag": d.name,
            "n_frames": len(m),
            "has_truth": w is not None and bool(w.notna().any()),
            "states": {str(k): int(v) for k, v in states.items()},
            "W_min": _safe(w.min()) if w is not None else None,
            "W_max": _safe(w.max()) if w is not None else None,
        })
    return out


WEATHER_COLS = ["Rainfall", "TrackTemp", "AirTemp", "Humidity"]


def _races_from_feature_index() -> list[dict]:
    """The race list rebuilt from index.csv, for deployments with no frames."""
    idx_path = settings.features_dir / "facebook__dinov2-base" / "index.csv"
    if not idx_path.exists():
        return []
    idx = pd.read_csv(idx_path)
    out = []
    for tag, g in idx.groupby("race", sort=True):
        w = g["W_smooth"] if "W_smooth" in g else None
        states = g["state"].value_counts().to_dict() if "state" in g else {}
        out.append({
            "tag": str(tag),
            "n_frames": len(g),
            "has_truth": w is not None and bool(w.notna().any()),
            "states": {str(k): int(v) for k, v in states.items()},
            "W_min": _safe(w.min()) if w is not None else None,
            "W_max": _safe(w.max()) if w is not None else None,
        })
    return out


def frame_quality(tag: str) -> dict[str, str]:
    """
    file -> 'ok' | 'no_track' | 'audited_out', for one race.

    Broadcast cuts to crowds, garages, podiums and full-screen graphics. Those
    frames still get a wetness score at inference -- the model will happily read
    a grandstand -- and on a wet race like 2021 Belgian that is a quarter of the
    clip.

    Two sources, and the stronger one wins:

      audited_out  a human looked at the frame and rejected it
                   (data/labels/audit_*.csv). Also why it is absent from the
                   feature cache, so it has no shot-filter row to look up.
      no_track     the zero-shot CLIP shot filter scored its SHOT below the
                   track-visible threshold (features/*/shot_filter.csv).

    Read from cached CSVs, never recomputed: the scores already exist for every
    extracted frame, and re-running CLIP to learn something already on disk
    would cost a forward pass per frame for an identical answer.

    Returns {} when neither source is available -- an uploaded video has no
    cached scores, and the caller should treat "unknown" as "not claimed".
    """
    out: dict[str, str] = {}

    for f in sorted(settings.labels_dir.glob("audit_*.csv")):
        if f.stem[len("audit_"):] != tag:
            continue
        d = pd.read_csv(f)
        if "verdict" in d.columns:
            out.update({r.file: "audited_out"
                        for r in d.itertuples() if r.verdict == "drop"})

    sf = settings.features_dir / "facebook__dinov2-base" / "shot_filter.csv"
    if sf.exists():
        d = pd.read_csv(sf)
        d = d[d["race"] == tag]
        if "keep" in d.columns:
            for r in d.itertuples():
                # audited_out is a human verdict and outranks the filter.
                if r.file not in out:
                    out[r.file] = "ok" if bool(r.keep) else "no_track"
    return out


def _stat(series) -> dict | None:
    """min/max/mean of a numeric column, or None if it carries nothing."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return None
    return {"min": _safe(s.min()), "max": _safe(s.max()), "mean": _safe(s.mean())}


def _rainfall_frac(series) -> float | None:
    """Fraction of session samples FastF1 flagged as raining."""
    s = series.dropna()
    if s.empty:
        return None
    if s.dtype == object:
        s = s.astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False})
        s = s.dropna()
        if s.empty:
            return None
    return _safe(float(s.astype(bool).mean()))


def race_weather(tag: str) -> dict:
    """
    Session weather for one race, straight from FastF1 via labels_<tag>.csv.

    This is SESSION-level and deliberately not per-frame. The weather stream is on
    the session clock; the video is an edited highlight, and for the 22 flat races
    `session_time_s` is a linear fiction over cut footage (see CONTEXT §7). Joining
    weather onto individual frames through that mapping would produce a number for
    every frame that looks precise and means nothing. A range over the session is
    the strongest honest statement available, so that is what is served.
    """
    path = settings.labels_dir / f"labels_{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"no label data for race {tag!r}")

    df = pd.read_csv(path)
    present = [c for c in WEATHER_COLS if c in df.columns]
    stats = {
        "track_temp_c": _stat(df["TrackTemp"]) if "TrackTemp" in df else None,
        "air_temp_c": _stat(df["AirTemp"]) if "AirTemp" in df else None,
        "humidity_pct": _stat(df["Humidity"]) if "Humidity" in df else None,
    }
    rain = _rainfall_frac(df["Rainfall"]) if "Rainfall" in df else None

    points = []
    if present:
        for _, r in df.iterrows():
            points.append({
                "session_time_s": _safe(r.get("session_time_s")) or 0.0,
                "track_temp_c": _safe(r.get("TrackTemp")),
                "air_temp_c": _safe(r.get("AirTemp")),
                "humidity_pct": _safe(r.get("Humidity")),
            })

    return {
        "tag": tag,
        # 2021 Belgian is the one race with a Rainfall flag but no temperatures --
        # it was labelled manually and FastF1 had no usable session stream.
        "available": any(v is not None for v in stats.values()) or rain is not None,
        "n_points": len(points),
        "rainfall_frac": rain,
        "rained": None if rain is None else rain > 0,
        **stats,
        "points": points,
    }


COMPOUND_ORDER = ["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD",
                  "INTERMEDIATE", "WET"]


def race_tyres(tag: str) -> dict:
    """
    What the field actually ran at this race, plus the same circuit's other events.

    Read straight from the table `scripts/tyre_guide.py` generates. Two things
    this is NOT:

    - a model output. Nothing in this repo predicts a dry compound; the wetness
      model only distinguishes wet / intermediate / slick. These are the compounds
      teams chose, which is evidence rather than a recommendation.
    - comparable across circuits. Pirelli nominates three of C1-C5 per event and
      FastF1 reports them as SOFT/MEDIUM/HARD *relative to that nomination*, so a
      Monza HARD and a Monaco SOFT are different rubber. Compare within a race.
    """
    path = settings.labels_dir / "tyre_guide.csv"
    if not path.exists():
        raise FileNotFoundError(
            "tyre_guide.csv missing -- run `python scripts/tyre_guide.py`")

    df = pd.read_csv(path)
    row = df[df["tag"] == tag]
    if row.empty:
        raise FileNotFoundError(f"no tyre data for race {tag!r}")
    r = row.iloc[0]

    compounds = []
    for name in COMPOUND_ORDER:
        share = _safe(r.get(f"{name.lower()}_lap_share"))
        if not share:
            continue
        compounds.append({
            "name": name,
            "lap_share": share,
            "stints": int(r.get(f"{name.lower()}_stints") or 0),
            "median_stint_laps": _safe(r.get(f"{name.lower()}_median_stint")),
            "wet_weather": name in ("INTERMEDIATE", "WET"),
        })

    same = df[df["circuit"] == r["circuit"]]
    return {
        "tag": tag,
        "circuit": str(r["circuit"]),
        "peak_call": None if pd.isna(r.get("peak_call")) else str(r["peak_call"]),
        "peak_headline": None if pd.isna(r.get("peak_headline")) else str(r["peak_headline"]),
        "states_seen": None if pd.isna(r.get("states_seen")) else str(r["states_seen"]),
        "W_max": _safe(r.get("W_max")),
        "total_laps": int(r.get("total_laps") or 0),
        "slick_share": _safe(r.get("slick_share")),
        "wet_share": _safe(r.get("wet_share")),
        "unknown_share": _safe(r.get("unknown_frac")),
        "compounds": compounds,
        "circuit_events": int(len(same)),
        "circuit_races": sorted(same["tag"].tolist()),
        "circuit_wet_share_mean": _safe(same["wet_share"].mean()),
    }


def race_truth(tag: str, source: str = "manifest") -> dict:
    """
    Ground-truth series for one race.

    source=manifest -> per-frame, video clock, aligned to predictions
    source=labels   -> per-5s, session clock, whole race
    """
    if source == "manifest":
        path = settings.frames_dir / tag / "manifest.csv"
        time_col = "video_time_s"
    elif source == "labels":
        path = settings.labels_dir / f"labels_{tag}.csv"
        time_col = "session_time_s"
    else:
        raise ValueError("source must be 'manifest' or 'labels'")

    if not path.exists():
        raise FileNotFoundError(f"no {source} data for race {tag!r}")

    df = pd.read_csv(path)
    points = []
    for _, r in df.iterrows():
        points.append({
            "video_time_s": _safe(r.get("video_time_s", r.get(time_col))) or 0.0,
            "session_time_s": _safe(r.get("session_time_s")),
            "W_smooth": _safe(r.get("W_smooth")),
            "state": r.get("state") if isinstance(r.get("state"), str) else None,
            "band": r.get("band") if isinstance(r.get("band"), str) else None,
        })
    return {"tag": tag, "n_points": len(points), "source": source, "points": points}
