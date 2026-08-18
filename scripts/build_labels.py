#!/usr/bin/env python3
"""
build_labels.py  --  Step 1 of Weather Whiplash.

Generates a ground-truth track-condition timeline for an F1 session WITHOUT
touching any video, by reading what tyres the field was actually running.

Core idea
---------
A single frame cannot tell you "drying" -- drying is a direction, not a look.
But the field's tyre choice over time gives you a continuous wetness signal:

    W_field(t) = (1.0*n_wet + 0.5*n_inter + 0.0*n_slick) / n_running

That is a 0-1 scalar on the SAME scale your image model will predict, derived
from ~20 race engineers continuously estimating the surface. Its slope is your
drying / wetting signal.

The smoothing / slope / state-machine half of this lives in model/temporal.py,
because the live inference path needs exactly the same code with W coming from
the ViT's softmax instead of tyre compounds. What is left in this file is only
the part that is specific to deriving W from what the field was running.

Usage
-----
    python scripts/build_labels.py --year 2022 --gp Monaco --session R
    python scripts/build_labels.py --selftest    # no network, verifies the math

Output
------
    labels_<year>_<gp>_<session>.csv   one row per sample interval
    labels_<year>_<gp>_<session>.png   visual sanity check (the important bit)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.temporal import (  # noqa: E402
    SAMPLE_INTERVAL_S,
    THRESH_DAMP,
    THRESH_WET,
    derive_temporal,
)

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------
# Sampling / smoothing / threshold config is shared, and lives in
# model.temporal. Only the ground-truth-specific knobs are set here.

PIT_LAG_S = 90.0             # teams pit AFTER conditions change; see note below

WET_COMPOUNDS   = {"WET"}
INTER_COMPOUNDS = {"INTERMEDIATE"}
SLICK_COMPOUNDS = {
    "SOFT", "MEDIUM", "HARD",
    "HYPERSOFT", "ULTRASOFT", "SUPERSOFT",
}


# --------------------------------------------------------------------------
# PURE LOGIC  (network-free, unit-testable)
# --------------------------------------------------------------------------

def compound_wetness(compound):
    """Map a tyre compound to the surface wetness it implies. None = unknown."""
    if not isinstance(compound, str):
        return None
    c = compound.strip().upper()
    if c in WET_COMPOUNDS:
        return 1.0
    if c in INTER_COMPOUNDS:
        return 0.5
    if c in SLICK_COMPOUNDS:
        return 0.0
    return None


def build_field_timeline(laps, sample_times_s):
    """
    laps: DataFrame with columns Driver, Compound, LapStartTime, Time (timedeltas)
    sample_times_s: 1-D array of session seconds to sample at

    Returns DataFrame indexed by sample time with compound fractions and W_field.
    """
    start = laps["LapStartTime"].dt.total_seconds().to_numpy(dtype=float)
    end = laps["Time"].dt.total_seconds().to_numpy(dtype=float)
    wet_val = np.array([compound_wetness(c) for c in laps["Compound"]], dtype=object)

    # drop laps we can't place in time or can't classify
    keep = ~(np.isnan(start) | np.isnan(end)) & np.array(
        [v is not None for v in wet_val]
    )
    start, end = start[keep], end[keep]
    wet_val = np.array([float(v) for v in wet_val[keep]], dtype=float)

    if len(start) == 0:
        raise ValueError("No usable laps -- check the session loaded correctly.")

    t = np.asarray(sample_times_s, dtype=float)

    # active[i, j] = lap i covers sample time j
    active = (start[:, None] <= t[None, :]) & (t[None, :] < end[:, None])

    n_running = active.sum(axis=0)
    n_wet = (active & (wet_val[:, None] == 1.0)).sum(axis=0)
    n_inter = (active & (wet_val[:, None] == 0.5)).sum(axis=0)
    n_slick = (active & (wet_val[:, None] == 0.0)).sum(axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        w_field = np.where(
            n_running > 0,
            (1.0 * n_wet + 0.5 * n_inter) / np.maximum(n_running, 1),
            np.nan,
        )

    return pd.DataFrame(
        {
            "session_time_s": t,
            "n_running": n_running,
            "frac_wet": np.where(n_running > 0, n_wet / np.maximum(n_running, 1), np.nan),
            "frac_inter": np.where(n_running > 0, n_inter / np.maximum(n_running, 1), np.nan),
            "frac_slick": np.where(n_running > 0, n_slick / np.maximum(n_running, 1), np.nan),
            "W_field": w_field,
        }
    )


def apply_pit_lag(df, lag_s=PIT_LAG_S, interval_s=SAMPLE_INTERVAL_S):
    """
    Teams pit AFTER the track changes, so the compound signal trails reality.
    The tyres running at t+lag reflect the surface at t. Shift the signal
    earlier so labels line up with what a camera would have seen.
    """
    shift = int(round(lag_s / interval_s))
    out = df.copy()
    out["W_field_lagcorr"] = out["W_field"].shift(-shift)
    return out


def add_derived_columns(df, interval_s=SAMPLE_INTERVAL_S):
    """
    Pick the W column this pipeline trusts, then hand it to the shared state
    machine. The live path does the same thing with its own W column.
    """
    out = df.copy()
    base = out["W_field_lagcorr"] if "W_field_lagcorr" in out else out["W_field"]
    for col, values in derive_temporal(base, out["session_time_s"], interval_s).items():
        out[col] = values
    return out


def join_weather(df, weather):
    """Attach the per-minute weather stream by nearest timestamp."""
    if weather is None or len(weather) == 0:
        for c in ["Rainfall", "TrackTemp", "AirTemp", "Humidity"]:
            df[c] = np.nan
        return df

    w = weather.copy()
    w["session_time_s"] = w["Time"].dt.total_seconds()
    w = w.sort_values("session_time_s")
    cols = [c for c in ["Rainfall", "TrackTemp", "AirTemp", "Humidity"] if c in w.columns]

    return pd.merge_asof(
        df.sort_values("session_time_s"),
        w[["session_time_s"] + cols],
        on="session_time_s",
        direction="nearest",
        tolerance=90.0,
    )


# --------------------------------------------------------------------------
# PLOT  (this is your verification artifact -- look at it before moving on)
# --------------------------------------------------------------------------

def plot_timeline(df, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mins = df["session_time_s"] / 60.0
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True, height_ratios=[2, 1]
    )

    ax1.fill_between(mins, 0, df["frac_wet"], label="full wets", alpha=0.55)
    ax1.fill_between(mins, df["frac_wet"], df["frac_wet"] + df["frac_inter"],
                     label="intermediates", alpha=0.55)
    ax1.fill_between(mins, df["frac_wet"] + df["frac_inter"], 1.0,
                     label="slicks", alpha=0.55)
    ax1.plot(mins, df["W_smooth"], color="black", lw=2.2, label="W (ground truth)")
    ax1.axhline(THRESH_WET, ls="--", lw=1, color="0.35")
    ax1.axhline(THRESH_DAMP, ls="--", lw=1, color="0.35")
    ax1.set_ylabel("field compound share  /  W")
    ax1.set_ylim(0, 1)
    ax1.legend(loc="upper right", fontsize=8, ncol=4)
    ax1.set_title(title)

    colors = {"wet": "#1f4e8c", "damp": "#3f8fd0", "drying": "#e08a1e",
              "wetting": "#b5322e", "dry": "#3f9e4d", "unknown": "0.8"}
    for state, c in colors.items():
        mask = df["state"] == state
        if mask.any():
            ax2.scatter(mins[mask], np.full(mask.sum(), 1), s=14, c=c, label=state)
    ax2.set_yticks([])
    ax2.set_xlabel("session time (minutes)")
    ax2.set_ylabel("state")
    ax2.legend(loc="upper right", fontsize=8, ncol=6)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------
# SELF TEST  (runs with no network -- proves the math before you burn a session)
# --------------------------------------------------------------------------

def selftest():
    """Synthetic race: everyone on wets, transitioning to inters, then slicks."""
    print("Self-test: synthetic wet->inter->slick race\n")

    rows = []
    n_drivers, lap_s = 18, 90.0
    for d in range(n_drivers):
        # each driver switches at a slightly different time (the real signal)
        to_inter = 1100 + d * 35
        to_slick = 2400 + d * 30
        for lap in range(40):
            t0, t1 = lap * lap_s, (lap + 1) * lap_s
            comp = "WET" if t0 < to_inter else ("INTERMEDIATE" if t0 < to_slick else "SOFT")
            rows.append({
                "Driver": f"D{d:02d}",
                "Compound": comp,
                "LapStartTime": pd.to_timedelta(t0, unit="s"),
                "Time": pd.to_timedelta(t1, unit="s"),
            })
    laps = pd.DataFrame(rows)

    t = np.arange(0, 40 * lap_s, SAMPLE_INTERVAL_S)
    df = build_field_timeline(laps, t)
    df = apply_pit_lag(df)
    df = add_derived_columns(df)

    seen = df["state"].tolist()
    order = []
    for s in seen:
        if s != "unknown" and (not order or order[-1] != s):
            order.append(s)

    print(f"  samples:        {len(df)}")
    print(f"  W range:        {df['W_smooth'].min():.2f} -> {df['W_smooth'].max():.2f}")
    print(f"  state sequence: {' -> '.join(order)}")

    assert "drying" in seen, "FAIL: drying never detected"
    assert df["W_smooth"].max() > 0.9, "FAIL: never registered fully wet"
    assert df["W_smooth"].min() < 0.1, "FAIL: never registered fully dry"
    print("\n  PASS -- 'drying' emerges from the slope, exactly as designed.")

    plot_timeline(df, "SELF-TEST (synthetic)", "selftest_timeline.png")
    return df


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--gp", default="Monaco")
    ap.add_argument("--session", default="R")
    ap.add_argument("--cache", default="./f1_cache")
    ap.add_argument("--lag", type=float, default=PIT_LAG_S)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    import os

    import fastf1

    os.makedirs(args.cache, exist_ok=True)
    fastf1.Cache.enable_cache(args.cache)

    print(f"Loading {args.year} {args.gp} {args.session} ...")
    session = fastf1.get_session(args.year, args.gp, args.session)
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = session.laps
    print(f"  {len(laps)} laps, {laps['Driver'].nunique()} drivers")
    print(f"  compounds seen: {sorted(set(laps['Compound'].dropna()))}")

    t_end = laps["Time"].dt.total_seconds().max()
    t = np.arange(0, t_end, SAMPLE_INTERVAL_S)

    df = build_field_timeline(laps, t)
    df = apply_pit_lag(df, lag_s=args.lag)
    df = add_derived_columns(df)
    df = join_weather(df, session.weather_data)

    tag = f"{args.year}_{args.gp}_{args.session}".replace(" ", "")
    csv_path = f"labels_{tag}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  wrote {csv_path}  ({len(df)} rows)")

    print("\n  state distribution:")
    for state, n in df["state"].value_counts().items():
        print(f"    {state:<10} {n:>5}  ({n / len(df) * 100:.1f}%)")

    plot_timeline(df, f"{args.year} {args.gp} {args.session}", f"labels_{tag}.png")

    print("\n  NEXT: open the PNG. You should see the compound bands migrate")
    print("  and W fall. If the shape is wrong, fix --lag before extracting frames.")


if __name__ == "__main__":
    sys.exit(main())
