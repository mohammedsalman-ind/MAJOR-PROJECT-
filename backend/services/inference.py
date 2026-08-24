"""
The pipeline: pixels -> W -> track state.

The state machine is NOT reimplemented here. `model.temporal.derive_temporal`
owns the ordering -- smooth, then slope, then band off the smoothed series -- and
both the label generator and this path call it, so they cannot drift.

derive_temporal returns a dict of columns (not a DataFrame), and two of those
columns are plain Python lists. Handle it as a dict.
"""

# The three weather features the two-stage head was trained on.
# Must match the columns recorded in the bundle's `weather_cols` key.
# Originally defined in scripts/train_two_stage.py; copied here so the backend
# has no runtime dependency on training scripts.
_WEATHER_COLS_MODEL = ["Rainfall", "TrackTemp", "Humidity"]

import math
from pathlib import Path

import numpy as np
import pandas as pd

from backend.config import settings
from backend.services.model import registry


def _clean(x):
    """JSON has no NaN. Pydantic will happily emit one and break the client."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else f


def _summarise(W, times, interval_s, states=None, truth=None):
    from model.temporal import THRESH_DAMP, THRESH_WET

    duration = float(times.max() - times.min()) if len(times) else 0.0
    out = {
        "n_frames": int(len(W)),
        "duration_s": round(duration, 3),
        "interval_s": interval_s,
        "W_mean": round(float(np.mean(W)), 4),
        "W_min": round(float(np.min(W)), 4),
        "W_max": round(float(np.max(W)), 4),
        # Served rather than mirrored in the client. The UI had drifted to 0.25
        # for the damp threshold and printed it as fact -- "the thresholds the
        # state machine switches on" -- while the machine switched at 0.30. A
        # second copy of a constant is a second thing to be wrong.
        "thresholds": {"damp": THRESH_DAMP, "wet": THRESH_WET},
    }
    if states is not None:
        counts: dict[str, int] = {}
        for s in states:
            if s is not None:
                counts[s] = counts.get(s, 0) + 1
        out["state_counts"] = counts
    if truth is not None:
        m = ~np.isnan(truth)
        if m.any():
            out["mae_vs_truth"] = round(float(np.abs(W[m] - truth[m]).mean()), 4)
    return out


# Gap above which two consecutive samples are NOT one continuous run of
# broadcast. Same value train_head.assign_blocks uses to group frames, and for
# the same reason -- if the two disagreed, the model would be trained on one
# definition of "contiguous" and scored on another.
BLOCK_GAP_S = 2.0


def _weather_matrix(idx, labels_dir, fill):
    """
    Per-frame weather joined to each frame's session_time by nearest sample.

    `fill` MUST be the frozen preprocessing statistic from the model bundle,
    not recomputed from the race being scored -- 2021 Belgian has a rainfall
    flag and no temperatures, so its own median is NaN, which propagates into
    the gate and raises `Input X contains NaN`.

    Ported verbatim from scripts/train_two_stage.py so the column order and
    imputation cannot drift from what the head was fitted on.
    """
    import pandas as pd  # already imported at module level, but kept explicit

    rows = []
    for race, g in idx.groupby("race", sort=False):
        path = labels_dir / f"labels_{race}.csv"
        if not path.exists():
            rows.append(pd.DataFrame(np.nan, index=g.index,
                                     columns=_WEATHER_COLS_MODEL))
            continue
        w = pd.read_csv(path)
        if "Rainfall" in w:
            w["Rainfall"] = (w["Rainfall"].astype(str).str.strip().str.lower()
                             .map({"true": 1.0, "false": 0.0}))
        for c in _WEATHER_COLS_MODEL:
            w[c] = pd.to_numeric(w.get(c), errors="coerce")
        w = (w[["session_time_s"] + _WEATHER_COLS_MODEL]
             .dropna(subset=["session_time_s"]).sort_values("session_time_s"))
        m = pd.merge_asof(
            g[["session_time_s"]].sort_values("session_time_s").reset_index(),
            w, on="session_time_s", direction="nearest")
        rows.append(m.set_index("index")[_WEATHER_COLS_MODEL])
    W = pd.concat(rows).reindex(idx.index)
    if not isinstance(fill, (pd.Series, dict)):
        fill = dict(zip(_WEATHER_COLS_MODEL, fill))
    return W.fillna(fill).fillna(0.0).to_numpy(dtype=float)


def _contiguous_runs(times, gap_s=BLOCK_GAP_S):
    """Index slices of `times` that are genuinely consecutive samples."""
    if len(times) == 0:
        return []
    breaks = np.flatnonzero(np.diff(times) > gap_s) + 1
    edges = [0, *breaks.tolist(), len(times)]
    # noqa on purpose: pairwise over one list, so the arms differ by one.
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]  # noqa: B905


def _derive_temporal_runs(W, times, interval_s):
    """
    derive_temporal, applied per contiguous run rather than across the whole clip.

    rolling_slope assumes a FIXED interval -- it builds its x-axis from
    `interval_s` alone and never looks at the timestamps. Feed it a series with a
    96-second hole in it (2023 Dutch has one; 18 of 41 races have gaps) and it
    treats that hole as one sample, so the slope across it is wrong by the ratio
    of the gap to the interval. Slope drives the state machine, the trend arrow
    and the tyre call, so that error lands on every headline output.

    Splitting first keeps the fixed-interval assumption true where it is applied,
    and leaves frames at a run boundary with no slope -- the honest answer,
    because nothing was sampled either side of the cut.
    """
    from model.temporal import derive_temporal

    n = len(W)
    out = {"W_smooth": np.full(n, np.nan), "slope": np.full(n, np.nan),
           "band": ["unknown"] * n, "state": [None] * n}
    runs = _contiguous_runs(times)
    for a, b in runs:
        t = derive_temporal(pd.Series(W[a:b]), pd.Series(times[a:b]), interval_s)
        out["W_smooth"][a:b] = np.asarray(t["W_smooth"], dtype=float)
        out["slope"][a:b] = np.asarray(t["slope"], dtype=float)
        out["band"][a:b] = list(t["band"])
        out["state"][a:b] = list(t["state"])
    return out, len(runs)


def _assemble(W, times, interval_s, mode, truth=None, truth_state=None, files=None,
              quality=None):
    """
    Build the per-frame rows, adding temporal columns only in temporal mode.

    `quality` maps filename -> 'ok' | 'no_track' | 'audited_out'. Frames with no
    track surface are EXCLUDED from the wetness series before any smoothing,
    slope or trend is computed. They are still returned and still scored -- the
    strip shows them -- but they are not measurements of the track and must not
    move the reading.

    This is not hypothetical. 2021 Belgian ends on five grandstand shots scoring
    0.000; left in the series they pulled smoothed W from 0.41 to 0.18, invented
    a drying trend, and produced "consider slicks soon" on a race abandoned for
    standing water. Median W over its track-visible frames is 0.625.
    """
    n = len(W)
    if quality and files is not None:
        vis = np.array([quality.get(f, "unknown") not in ("no_track", "audited_out")
                        for f in files])
    else:
        vis = np.ones(n, dtype=bool)

    rows = []
    temporal = None
    n_runs = 1
    if mode == "temporal":
        if vis.any():
            sub, n_runs = _derive_temporal_runs(W[vis], times[vis], interval_s)
        else:
            sub, n_runs = {"W_smooth": np.array([]), "slope": np.array([]),
                           "band": [], "state": []}, 0
        # Scatter back to full length; junk frames carry no temporal claim.
        temporal = {"W_smooth": np.full(n, np.nan), "slope": np.full(n, np.nan),
                    "band": [None] * n, "state": [None] * n}
        idx = np.flatnonzero(vis)
        temporal["W_smooth"][idx] = np.asarray(sub["W_smooth"], dtype=float)
        temporal["slope"][idx] = np.asarray(sub["slope"], dtype=float)
        for j, i in enumerate(idx):
            temporal["band"][i] = sub["band"][j]
            temporal["state"][i] = sub["state"][j]

    for i in range(len(W)):
        row = {"video_time_s": round(float(times[i]), 3),
               "W_pred": round(float(W[i]), 4)}
        if temporal is not None:
            row["W_smooth"] = _clean(np.asarray(temporal["W_smooth"])[i])
            row["slope"] = _clean(np.asarray(temporal["slope"])[i])
            row["band"] = temporal["band"][i]
            row["state"] = temporal["state"][i]
        if truth is not None:
            row["W_true"] = _clean(truth[i])
        if truth_state is not None:
            row["state_true"] = truth_state[i]
        if files is not None:
            row["file"] = files[i]
        rows.append(row)

    states = temporal["state"] if temporal is not None else None
    summary = _summarise(W, times, interval_s, states, truth)

    # The tyre call needs a trend, and a trend needs a real timeline. In raw
    # mode there is no state machine because the footage is cuts, so there is
    # nothing honest to advise on.
    advice = None
    if temporal is not None:
        from model.advice import from_clip, latest
        from model.temporal import clip_trend

        summary["contiguous_runs"] = n_runs

        # Prefer the per-frame slope, but it needs 45 consecutive seconds and
        # the median highlight shot is 1. When the state machine never got
        # enough continuous footage to commit to a direction, fall back to the
        # direction across the whole clip rather than claiming none at all.
        # Track-visible frames only -- same reason as above.
        series = [r.get("W_smooth") if r.get("W_smooth") is not None else r["W_pred"]
                  for r, keep in zip(rows, vis, strict=True) if keep]
        trend = clip_trend(series)
        summary["clip_trend"] = trend

        # Continuity, not the presence of a few trend frames, decides which call
        # to make. latest() reads the FINAL frame, which is only meaningful when
        # the footage runs unbroken to that point. On an edit the last frame is
        # as likely to be a podium shot as the state of the track.
        if n_runs == 1:
            visible_rows = [r for r, keep in zip(rows, vis, strict=True) if keep]
            advice = latest(visible_rows or rows)
        else:
            usable = [s for s in series if s is not None]
            w_typical = float(np.nanmedian(usable)) if usable else None
            advice = from_clip(trend, w_typical)
    return rows, summary, advice


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------

def analyze_video(path: Path, interval_s: float, mode: str, progress=None) -> dict:
    """Decode -> embed -> W -> (optionally) state."""
    import predict as predict_cli

    from backend.services import embed_cache

    bundle = registry.bundle

    # Hash first: on a repeat upload this skips decode AND embed, which is the
    # entire cost of the request.
    if progress:
        progress("hashing", 0, 0)
    key = embed_cache.key_for_file(path, interval_s, bundle)
    hit = embed_cache.get(key)

    if hit is not None:
        X, times = hit
        if progress:
            progress("cached", len(times), len(times))
    else:
        if progress:
            progress("decoding", 0, 0)
        imgs, times = predict_cli.frames_from_video(
            str(path), interval_s, bundle["crop_left_frac"], bundle["short_side"]
        )
        if not imgs:
            raise ValueError("no frames could be decoded from this file")

        def on_batch(done, total):
            if progress:
                progress("embedding", done, total)

        X = registry.embed(imgs, progress=on_batch)
        embed_cache.put(key, X, times)
    W = registry.predict_w(X)          # no session -> no weather -> single head

    if progress:
        # len(times), not len(imgs) -- on a cache hit nothing was decoded.
        progress("finalising", len(times), len(times))
    rows, summary, advice = _assemble(W, times, interval_s, mode)

    warnings = []
    if mode == "temporal":
        warnings.append(
            "Temporal states assume CONTINUOUS footage. If this is an edited "
            "highlight the timeline is a fiction and every drying/wetting call "
            "is meaningless -- use mode=raw."
        )
    return {"mode": mode, "source": path.name, "summary": summary,
            "frames": rows, "advice": advice, "warnings": warnings,
            "frames_available": False,
            "head": registry.head_info(used_weather=False)}


def _race_from_feature_cache(tag: str):
    """
    (X, times, truth, truth_state, files) sliced straight out of the cached index.

    This is what lets the service run where `data/frames/` does not exist -- a
    public deployment, where the extracted JPEGs are F1 broadcast stills and
    cannot be redistributed. `index.csv` is row-aligned to `features.npy` and
    already carries video_time_s, W_smooth, state and file, so everything the
    manifest provided is here except the pixels, and the pixels were only ever
    needed to produce the vectors that are already sitting in the file.

    Also strictly faster: no decode, no forward pass. The gallery answers in
    milliseconds instead of tens of seconds.

    Returns None when the race is not in the cache, so the caller can fall back
    to the JPEG path on a machine that has them.
    """
    base = settings.features_dir / "facebook__dinov2-base"
    idx_path, feat_path = base / "index.csv", base / "features.npy"
    if not (idx_path.exists() and feat_path.exists()):
        return None

    idx = pd.read_csv(idx_path)
    mask = (idx["race"] == tag).to_numpy()
    if not mask.any():
        return None

    rows = np.flatnonzero(mask)
    X = np.asarray(np.load(feat_path, mmap_mode="r")[rows], dtype=np.float32)
    g = idx.loc[mask].reset_index(drop=True)
    truth = g["W_smooth"].to_numpy(dtype=float) if "W_smooth" in g else None
    truth_state = g["state"].tolist() if "state" in g else None
    # `g` is returned in the manifest's place: it carries session_time_s, so the
    # weather head still runs. Without it the service silently fell back to the
    # plain ridge head and reported 0.174 on 2019 German where the weather head
    # gets 0.160 -- a real regression that looked like a data difference.
    return X, g["video_time_s"].to_numpy(dtype=float), truth, truth_state, g["file"].tolist(), g


def analyze_frames_dir(tag: str, mode: str, progress=None) -> dict:
    """
    Score an already-extracted race directory.

    These frames are preprocessed at extraction time (cropped and resized
    already), so they must NOT be cropped a second time -- that would cut another
    18% off an image that has already lost its timing tower.
    """
    from PIL import Image

    from backend.services import embed_cache

    d = settings.frames_dir / tag
    manifest = d / "manifest.csv"

    # Prefer the JPEGs when they are here: the manifest carries every extracted
    # frame, including the 25 the 2021 Belgian audit rejected, so the strip can
    # show what was thrown away and why. The feature cache holds only what
    # survived the audit.
    if manifest.exists():
        man = pd.read_csv(manifest)
        times = man["video_time_s"].to_numpy(dtype=float)
        files = man["file"].tolist()
        truth = man["W_smooth"].to_numpy(dtype=float) if "W_smooth" in man else None
        truth_state = man["state"].tolist() if "state" in man else None

        key = embed_cache.key_for_race(tag, registry.bundle)
        hit = embed_cache.get(key)
        if hit is not None:
            X, times = hit
            if progress:
                progress("cached", len(times), len(times))
        else:
            if progress:
                progress("loading", 0, len(man))
            imgs = [Image.open(d / f).convert("RGB") for f in man["file"]]

            def on_batch(done, total):
                if progress:
                    progress("embedding", done, total)

            X = registry.embed(imgs, progress=on_batch)
            embed_cache.put(key, X, times)
    else:
        # No frames on disk. That is the normal state of a public deployment --
        # the extracted JPEGs are F1 broadcast stills and are not redistributed.
        # Everything needed is in the cached index, and no decode or forward
        # pass happens at all.
        cached = _race_from_feature_cache(tag)
        if cached is None:
            raise FileNotFoundError(
                f"no frames and no cached features for race {tag!r}")
        X, times, truth, truth_state, files, man = cached
        if progress:
            progress("cached", len(times), len(times))

    # A dataset race HAS a session, so the weather-aware head can run. An upload
    # never can -- see analyze_video. Built with the training-time function so the
    # column order and the imputation cannot drift from what the head was fitted
    # on; getting that wrong lands the features somewhere the model has not been.
    weather = None
    if registry.weather_head_loaded and man is not None and "session_time_s" in man:
        try:
            wx = man[["session_time_s"]].copy()
            wx["race"] = tag
            weather = _weather_matrix(
                wx, labels_dir=settings.labels_dir,
                # The fill is frozen in the bundle. Recomputing it here would take
                # the median of ONE race, and for 2021 Belgian -- a rain flag and
                # no temperatures -- that median is itself NaN, so nothing gets
                # filled and the gate raises.
                fill=registry.weather_bundle.get("weather_fill"))
            # Decide here rather than letting predict_w quietly fall back, so the
            # head reported to the client is the head that actually ran.
            if not np.isfinite(weather).all():
                weather = None
        except Exception:
            weather = None       # any problem -> fall back, never fail the request

    W = registry.predict_w(X, weather)
    head = registry.head_info(used_weather=weather is not None)

    # Sampling interval is inferred; these dirs are sampled at a fixed rate but
    # aligned races can have gaps where OCR failed.
    interval_s = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    from backend.services import dataset as _ds
    quality = _ds.frame_quality(tag)
    rows, summary, advice = _assemble(W, times, interval_s, mode, truth,
                                      truth_state, files, quality)

    # Mark frames with no visible track surface, and report the error over the
    # ones that do. 2021 Belgian is why: 26 of its 110 frames are grandstands
    # and garages inheriting the race's wholesale W=1.0 label, so scoring them
    # measures the labelling shortcut rather than the model. BOTH numbers are
    # reported -- dropping the raw one would be marking your own homework.
    if quality:
        counts = {"ok": 0, "no_track": 0, "audited_out": 0}
        for row in rows:
            q = quality.get(row.get("file"), "unknown")
            row["quality"] = q
            if q in counts:
                counts[q] += 1
        summary["frames_with_track"] = counts["ok"]
        summary["frames_without_track"] = counts["no_track"] + counts["audited_out"]
        if truth is not None:
            visible = np.array([quality.get(r.get("file")) == "ok" for r in rows])
            m = visible & ~np.isnan(truth)
            if m.any():
                summary["mae_vs_truth_track_only"] = round(
                    float(np.abs(W[m] - truth[m]).mean()), 4)

    warnings = []
    if truth is not None:
        warnings.append(
            "mae_vs_truth is NOT a generalisation estimate -- this race is almost "
            "certainly in the training set. See /model for the honest CV figure."
        )
    if mode == "temporal":
        warnings.append(
            "Extracted highlight frames are cuts, not continuous time. Temporal "
            "states here are illustrative only."
        )
    return {"mode": mode, "source": f"frames/{tag}", "summary": summary,
            "frames": rows, "advice": advice, "warnings": warnings,
            "frames_available": (settings.frames_dir / tag).is_dir(), "head": head}
