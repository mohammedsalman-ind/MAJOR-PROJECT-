#!/usr/bin/env python3
"""
temporal.py  --  the shared state machine.

Everything in here turns a wetness signal W(t) in [0, 1] into a smoothed
series, a slope, a condition band, and a hysteretic state label.

It is deliberately agnostic about where W comes from:

    ground truth (build_labels.py)  W = field compound share
    live inference (Tuesday)        W = ViT softmax over {dry, damp, wet}

Both paths import this module, so the label generator and the live pipeline
run byte-identical logic. When the Friday validation against real pit timings
disagrees with reality, that is the classifier being wrong -- not two copies of
the state machine having drifted apart.

Nothing here touches the network, fastf1, or a DataFrame schema. Feed it a
pandas Series of W and a sample interval.
"""

import numpy as np

# --------------------------------------------------------------------------
# CONFIG  (shared by ground truth and inference -- change once, changes both)
# --------------------------------------------------------------------------

SAMPLE_INTERVAL_S = 5.0      # how often the signal is sampled
TREND_WINDOW_S    = 45.0     # window for slope estimation
EMA_ALPHA         = 0.15     # smoothing on W

# W thresholds -> discrete condition band
THRESH_WET  = 0.70           # above this: full wets territory
THRESH_DAMP = 0.30           # above this: intermediates territory

# Slope thresholds (W per second). ASYMMETRIC ON PURPOSE.
# A single threshold makes the state chatter every time the slope grazes it.
# Entering a trend needs conviction; leaving one needs the slope to truly flatten.
SLOPE_ENTER = 0.00025
SLOPE_EXIT  = 0.00008

# A candidate state must persist this many samples before we commit to it.
MIN_DWELL_SAMPLES = 4        # 20s at a 5s interval


# --------------------------------------------------------------------------
# PRIMITIVES
# --------------------------------------------------------------------------

def ema(series, alpha=EMA_ALPHA):
    return series.ewm(alpha=alpha, ignore_na=True).mean()


def rolling_slope(series, times_s, window_s=TREND_WINDOW_S, interval_s=SAMPLE_INTERVAL_S):
    """Least-squares slope (units: W per second) over a trailing window."""
    n = max(int(round(window_s / interval_s)), 3)
    vals = series.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    x = np.arange(n, dtype=float) * interval_s
    x_centered = x - x.mean()
    denom = (x_centered ** 2).sum()

    for i in range(n - 1, len(vals)):
        y = vals[i - n + 1 : i + 1]
        if np.isnan(y).any():
            continue
        out[i] = (x_centered * (y - y.mean())).sum() / denom
    return out


def classify_band(w):
    if np.isnan(w):
        return "unknown"
    if w >= THRESH_WET:
        return "wet"
    if w >= THRESH_DAMP:
        return "damp"
    return "dry"


def derive_states(w_series, slope_series):
    """
    Sequential state machine with hysteresis. Must be run over the whole series,
    not per-sample -- the current state determines how hard it is to leave.

    Without this the output flips wet/drying/wet/drying every few seconds as the
    slope grazes the threshold, which looks broken on a live dashboard.
    """
    states = []
    state = None
    pending = None
    pending_count = 0

    # strict: W and its slope are the same series measured twice. If they
    # ever differ in length that is a bug upstream, and silently walking
    # the shorter one would hide it behind a plausible-looking answer.
    for w, slope in zip(w_series, slope_series, strict=True):
        band = classify_band(w)

        if band == "unknown" or np.isnan(slope):
            states.append(band)
            continue

        # Sticky trends: once drying, keep drying until the slope really flattens.
        if state == "drying":
            candidate = "drying" if (slope < -SLOPE_EXIT and band != "dry") else band
        elif state == "wetting":
            candidate = "wetting" if (slope > SLOPE_EXIT and band != "wet") else band
        elif slope < -SLOPE_ENTER and band != "dry":
            candidate = "drying"
        elif slope > SLOPE_ENTER and band != "wet":
            candidate = "wetting"
        else:
            candidate = band

        if state is None:
            state = candidate
        elif candidate == state:
            pending, pending_count = None, 0
        else:
            if candidate == pending:
                pending_count += 1
            else:
                pending, pending_count = candidate, 1
            if pending_count >= MIN_DWELL_SAMPLES:
                state = candidate
                pending, pending_count = None, 0

        states.append(state)

    return states


# --------------------------------------------------------------------------
# CLIP-LEVEL TREND  (for footage too chopped for a slope)
# --------------------------------------------------------------------------

# How much W must move across a clip before the direction is worth naming.
# Below this the two ends are the same surface and the difference is noise.
CLIP_TREND_MIN_DELTA = 0.08


def clip_trend(w_series, min_frames=6, min_delta=CLIP_TREND_MIN_DELTA):
    """
    Direction across a WHOLE clip, when per-frame slope is unavailable.

    rolling_slope needs TREND_WINDOW_S (45s) of consecutive samples. Measured on
    this corpus, the median F1 highlight shot is **1 second** and only 0.5% of
    shots reach 45 -- so on edited footage the slope is undefined almost
    everywhere, and every drying/wetting call derived from it was really being
    computed across cuts between unrelated moments.

    This answers a weaker but honest question instead. Not "which way is the
    track going right now", which an edit cannot support, but "is the track
    drier at the end of this clip than the start". Compares the median of the
    first third against the median of the last third: medians because a single
    crowd shot scored 0.0 should not swing the answer, thirds because the middle
    is where the transition sits and including it would blunt the contrast.

    Order matters here and is real -- an edit reorders nothing, it only omits.
    Elapsed time between frames is fiction; sequence is not.

    Returns dict(direction, delta, first, last, n) or None when there is too
    little to say. direction is 'improving' | 'worsening' | 'steady'.
    """
    w = np.asarray([x for x in np.asarray(w_series, dtype=float) if not np.isnan(x)])
    if len(w) < min_frames:
        return None

    k = max(len(w) // 3, 1)
    first = float(np.median(w[:k]))
    last = float(np.median(w[-k:]))
    delta = last - first

    if abs(delta) < min_delta:
        direction = "steady"
    else:
        direction = "worsening" if delta > 0 else "improving"

    return {"direction": direction, "delta": round(delta, 4),
            "first": round(first, 4), "last": round(last, 4), "n": len(w)}


# --------------------------------------------------------------------------
# WIRING  (the one call both sides should make)
# --------------------------------------------------------------------------

def derive_temporal(w_series, times_s, interval_s=SAMPLE_INTERVAL_S):
    """
    W -> (W_smooth, slope, band, state).

    Call this rather than re-chaining the four primitives yourself; the order
    they run in (smooth BEFORE slope, band off the SMOOTHED series) is part of
    the contract, and it is the part most likely to be gotten subtly wrong in a
    second implementation.

    Returns a dict of columns, ready to drop onto a DataFrame or serialise.

    Note the .where(valid): ema(ignore_na=True) does NOT return NaN for a NaN
    input, it holds the last value flat. Left alone that turns "no signal" into
    a confident steady state -- the 2022 Suzuka red flag produced 126 minutes
    of 'damp' over an empty pit lane, which is exactly the kind of thing that
    poisons a training set without ever looking wrong. No input, no output.
    """
    valid = w_series.notna()
    w_smooth = ema(w_series).where(valid)
    slope = rolling_slope(w_smooth, times_s, interval_s=interval_s)
    return {
        "W_smooth": w_smooth,
        "slope": slope,
        "band": [classify_band(w) for w in w_smooth],
        "state": derive_states(w_smooth, slope),
    }
