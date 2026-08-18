#!/usr/bin/env python3
"""
validate_pit_timing.py  --  does the state machine call the change before the field does?

The gap this closes
-------------------
The two halves of the system have always been validated separately and the join
between them never was: the head is cross-validated against tyre-derived W, and
the state machine is unit-tested on synthetic ramps. Nothing had checked that a
`drying` call lands where a race engineer would say it did. CONTEXT.md flagged
this in the very first commit -- it is why temporal.py has exactly one
implementation -- and it stayed open until now.

Why this is NOT circular
------------------------
The obvious version of this test IS circular: W is computed from compound share,
so comparing label-derived states against compound changes compares W with
itself, and would produce meaninglessly good agreement.

This uses `W_pred_oof` instead -- the OUT-OF-FOLD prediction, where every frame
was scored by a model fitted on other races only. That model never saw this
race's footage and never saw its compounds. It read pixels. Comparing what it
read against when the field actually pitted is a genuine end-to-end test of the
chain: image -> W -> slope -> state.

The honest residual caveat: the model's TRAINING TARGET was compound-derived, so
it is optimised to track compound share in general. Agreement here says "it
learned to read wetness off pixels well enough to anticipate a held-out race's
strategy", not "it discovered tyre strategy independently".

What is measured
----------------
For each direction of change (drying = field moving to drier rubber, wetting =
the reverse), the field's crossover is taken as the MEDIAN pit time among the
stops that changed compound category. Median, not first: one gambler pitting
early is not the track changing, and the median is what a strategist means by
"the field has switched".

Lead time = field crossover - model's first matching call.
POSITIVE means the model called it BEFORE the field committed, which is the only
direction that has any operational value.

Usage
-----
    python scripts/validate_pit_timing.py
    python scripts/validate_pit_timing.py --races 2019_German_R --verbose
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

warnings.filterwarnings("ignore")

OOF = REPO_ROOT / "data" / "features" / "facebook__dinov2-base" / "oof_predictions_unfiltered.csv"
LABELS = REPO_ROOT / "data" / "labels"

# Same 2s threshold train_head.assign_blocks and the API both use. A gap is not
# a sample interval, and a slope across one is fiction.
BLOCK_GAP_S = 2.0


def contiguous_runs(times, gap_s=BLOCK_GAP_S):
    if len(times) == 0:
        return []
    breaks = np.flatnonzero(np.diff(times) > gap_s) + 1
    edges = [0, *breaks.tolist(), len(times)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def states_from_oof(g, interval_s=1.0):
    """Held-out W -> states, split at sampling gaps so no slope crosses a hole."""
    from model.temporal import derive_temporal

    g = g.sort_values("video_time_s")
    t = g["video_time_s"].to_numpy(float)
    w = g["W_pred_oof"].to_numpy(float)
    states = [None] * len(t)
    for a, b in contiguous_runs(t):
        out = derive_temporal(pd.Series(w[a:b]), pd.Series(t[a:b]), interval_s)
        states[a:b] = list(out["state"])
    return t, w, states


def video_to_session(tag):
    """Interpolator over the usable OCR-aligned rows."""
    p = LABELS / f"align_{tag}.csv"
    if not p.exists():
        return None
    a = pd.read_csv(p)
    if "usable" in a.columns:
        a = a[a["usable"] == True]  # noqa: E712
    a = a.dropna(subset=["video_time_s", "session_time_s"]).sort_values("video_time_s")
    if len(a) < 2:
        return None
    vt = a["video_time_s"].to_numpy(float)
    st = a["session_time_s"].to_numpy(float)
    return lambda x: np.interp(x, vt, st)


def field_crossovers(year, gp, cache):
    """
    Median pit time for each direction the field changed compound category.

    Returns {'drying': t_seconds|None, 'wetting': t_seconds|None} plus the raw
    stop times, on the session clock.
    """
    import fastf1
    from build_labels import compound_wetness

    fastf1.Cache.enable_cache(str(cache))
    s = fastf1.get_session(year, gp, "R")
    s.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = s.laps

    drier, wetter = [], []
    for _drv, d in laps.groupby("Driver"):
        d = d.sort_values("LapNumber")
        wet = [compound_wetness(c) for c in d["Compound"]]
        pit = d["PitInTime"].to_numpy()
        for i in range(len(d) - 1):
            a, b = wet[i], wet[i + 1]
            if a is None or b is None or a == b or pd.isna(pit[i]):
                continue
            t = pd.Timedelta(pit[i]).total_seconds()
            (drier if b < a else wetter).append(t)

    out = {}
    for name, arr in (("drying", drier), ("wetting", wetter)):
        out[name] = (float(np.median(arr)) if arr else None, sorted(arr))
    return out


def first_call(times_s, states, want):
    """Session time of the first frame the machine called `want`."""
    for t, s in zip(times_s, states):
        if s == want:
            return float(t)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--races", nargs="*", help="tags; default = every aligned race with movement")
    ap.add_argument("--cache", default=str(REPO_ROOT / "f1_cache"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if not OOF.exists():
        raise SystemExit(f"missing {OOF} -- run train_head.py first")
    oof = pd.read_csv(OOF)

    default = ["2019_German_R", "2020_Turkish_R", "2022_Monaco_R", "2022_Japanese_R",
               "2021_EmiliaRomagna_R", "2023_Dutch_R", "2024_Canadian_R", "2025_Belgian_R"]
    tags = args.races or [t for t in default if t in set(oof["race"])]

    print("  Held-out (out-of-fold) predictions vs when the field actually pitted.")
    print("  Lead time > 0 means the model called the change BEFORE the field committed.\n")

    rows = []
    for tag in tags:
        g = oof[oof["race"] == tag]
        if g.empty:
            print(f"  {tag}: no OOF rows")
            continue
        conv = video_to_session(tag)
        if conv is None:
            print(f"  {tag}: no usable alignment -- cannot place frames on the session clock")
            continue

        year, gp = int(tag[:4]), tag[5:-2]
        try:
            cross = field_crossovers(year, gp, args.cache)
        except Exception as exc:
            print(f"  {tag}: FastF1 failed -- {type(exc).__name__}: {exc}")
            continue

        vt, w, states = states_from_oof(g)
        st = conv(vt)

        for direction in ("drying", "wetting"):
            field_t, stops = cross[direction]
            model_t = first_call(st, states, direction)
            if field_t is None and model_t is None:
                continue
            lead = None if (field_t is None or model_t is None) else field_t - model_t
            rows.append({
                "race": tag, "direction": direction,
                "n_stops": len(stops),
                "model_s": model_t, "field_s": field_t, "lead_s": lead,
            })
            if args.verbose and stops:
                print(f"    {tag} {direction}: {len(stops)} stops, "
                      f"first {min(stops):.0f}s median {np.median(stops):.0f}s last {max(stops):.0f}s")

    if not rows:
        print("  nothing comparable")
        return 0

    df = pd.DataFrame(rows)
    show = df.copy()
    for c in ("model_s", "field_s", "lead_s"):
        show[c] = show[c].map(lambda v: "-" if pd.isna(v) else f"{v:,.0f}")
    print(show.to_string(index=False))

    # Why so few events are comparable at all. This is the real result: the
    # trend window is longer than any continuous shot in the footage, so on most
    # races the state machine can never commit to a direction.
    from model.temporal import TREND_WINDOW_S
    need = max(int(round(TREND_WINDOW_S / 1.0)), 3)
    lens = []
    for tag in tags:
        g = oof[oof["race"] == tag]
        if g.empty:
            continue
        t = np.sort(g["video_time_s"].to_numpy(float))
        lens += [b - a for a, b in contiguous_runs(t)]
    if lens:
        lens = np.array(lens)
        print("\n  Why so few are comparable:")
        print(f"    rolling_slope needs {need} consecutive samples at 1s")
        print(f"    unbroken runs in this footage: median {int(np.median(lens))}, "
              f"longest {lens.max()}")
        print(f"    runs long enough for one slope: {(lens >= need).sum()} of {len(lens)} "
              f"({100 * (lens >= need).mean():.1f}%)")
        print("    -> on edited highlights the state machine mostly cannot")
        print("       commit to a direction at all. That is a property of the")
        print("       FOOTAGE, not of the model. See WHATS_LEFT.md section 1.")

    ok = df.dropna(subset=["lead_s"])
    print()
    if len(ok):
        called_early = (ok["lead_s"] > 0).sum()
        print(f"  comparable events: {len(ok)}")
        print(f"  model called it first: {called_early}/{len(ok)}")
        print(f"  median lead: {ok['lead_s'].median():,.0f}s "
              f"(range {ok['lead_s'].min():,.0f} to {ok['lead_s'].max():,.0f})")
    missed = df["model_s"].isna().sum()
    if missed:
        print(f"  events the model never called: {missed}")
    print("\n  Reminder: OOF means the model never saw these races. But its training")
    print("  target was compound-derived, so this measures how well it anticipates")
    print("  strategy from pixels -- not that it discovered strategy independently.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
