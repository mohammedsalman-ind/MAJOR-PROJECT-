#!/usr/bin/env python3
"""
train_two_stage.py  --  the optional weather-aware head.

WHY THIS EXISTS
---------------
The single ridge head in train_head.py fits, almost exactly:

    pred = 0.130 + 0.370 * W

The dry floor (0.13 on a bone-dry track) and the wet ceiling (0.50 where the
truth is 1.0) are not two problems. They are one: the model expresses 37% of the
range around a fixed intercept. Measured, and NOT caused by the regulariser --
the slope stays ~0.37 at alpha 1, 10, 100 and 1000. The signal runs out.

Two changes attack the two halves separately, and they compose:

  a GATE on "is there water at all"   kills the intercept
  WEATHER in the features             improves the slope

Gate first, because a classifier has no continuous mean to shrink toward. Stage 2
is the same ridge, but fitted only on water-positive frames, so its own training
mean is not dragged down by 2,900 zeros.

WEATHER IS OPTIONAL, AND THAT IS THE POINT
------------------------------------------
FastF1 gives Rainfall / TrackTemp / Humidity per session. Adding them lifts the
gate from AUC 0.816 to 0.901 -- more than every pooling, cropping and tree-head
experiment combined (those moved it 0.811 -> 0.8195).

But an uploaded clip has no session attached, so this head CANNOT serve the
upload path. It is for the case where an operator knows the conditions -- a real
race weekend, where those numbers are on the timing screens. `model/w_head.joblib`
remains the fallback and is not touched by this script.

AirTemp is deliberately excluded: collinear with TrackTemp, and dropping it
measured slightly better. Water leaves the surface, not the air.

HONEST NUMBERS
--------------
The ramp (a, b) is chosen INSIDE each training fold, never on the fold it is
scored on. Measured 2026-08-09, nested, against the single-stage baseline:

    select      MAE      R2      dry FPR   high-W recall   band acc
    baseline    0.1677   0.3157    6.72%       54.7%        72.94%
    dry_fpr     0.1227   0.3661    4.30%       70.6%        76.40%   <- default
    mae         0.1195   0.3923    8.15%       79.4%        77.41%

Both beat the baseline on every metric except dry FPR under `select=mae`, which
is exactly the trade the criterion names. `dry_fpr` is the default because a
track-condition UI calling a dry track wet is the expensive error.

Usage
-----
    python scripts/train_two_stage.py
    python scripts/train_two_stage.py --select mae
    python scripts/train_two_stage.py --save
    python scripts/train_two_stage.py --selftest
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.train_head import (  # noqa: E402
    ALPHAS,
    DEFAULT_FEATURES,
    _fit,
    _pipeline,
    check_not_stale,
    load,
)

WEATHER_COLS = ["Rainfall", "TrackTemp", "Humidity"]
WATER = 0.05            # stage-1 target: W > this means water is present
GATE_C = 0.01           # won every fold across the whole gate sweep
N_SPLITS = 5

# Ramp gate: dead below a, saturating above b. The deadzone removes the floor;
# the saturation stops a confidently-wet frame being scaled down, which is what
# cost the plain `p * W` soft gate its recall.
RAMP_GRID = [(round(a, 2), round(b, 2))
             for a in np.arange(0.30, 0.85, 0.05)
             for b in np.arange(a + 0.05, 1.01, 0.05)]


def weather_matrix(idx, labels_dir=None, fill=None):
    """
    Per-frame weather, joined to each frame's session_time by nearest sample.

    Session-level data on a per-frame axis: inside one session these barely move
    (TrackTemp within-race SD is 0.9 C against 10.1 C between races), so this is
    mostly setting the level for the session rather than tracking the lap.

    `fill` is the per-column value used for missing weather, and it MUST be
    passed at inference. Imputing with the median of whatever frame you happen to
    be holding is fine over 41 races and wrong over one: 2021 Belgian has a
    rainfall flag and no temperatures at all, so its own median is NaN, fillna
    does nothing, and the gate gets NaN and raises. The fill is a preprocessing
    statistic and has to travel with the model, exactly like a scaler's mean.
    Training captures it with `weather_fill()`; the bundle stores it.
    """
    labels_dir = labels_dir or REPO_ROOT / "data" / "labels"
    rows = []
    for race, g in idx.groupby("race", sort=False):
        path = Path(labels_dir) / f"labels_{race}.csv"
        if not path.exists():
            rows.append(pd.DataFrame(np.nan, index=g.index, columns=WEATHER_COLS))
            continue
        w = pd.read_csv(path)
        if "Rainfall" in w:
            w["Rainfall"] = (w["Rainfall"].astype(str).str.strip().str.lower()
                             .map({"true": 1.0, "false": 0.0}))
        for c in WEATHER_COLS:
            w[c] = pd.to_numeric(w.get(c), errors="coerce")
        w = (w[["session_time_s"] + WEATHER_COLS]
             .dropna(subset=["session_time_s"]).sort_values("session_time_s"))
        m = pd.merge_asof(
            g[["session_time_s"]].sort_values("session_time_s").reset_index(),
            w, on="session_time_s", direction="nearest")
        rows.append(m.set_index("index")[WEATHER_COLS])
    W = pd.concat(rows).reindex(idx.index)
    if fill is None:
        fill = W.median(numeric_only=True)
    # isinstance, NOT hasattr(fill, "index") -- a plain list has an .index METHOD,
    # so that check passed the list straight through to fillna, which rejects it.
    if not isinstance(fill, (pd.Series, dict)):
        fill = dict(zip(WEATHER_COLS, fill))
    # The trailing 0.0 is a backstop for a column missing everywhere AND absent
    # from the stored fill -- a neutral constant beats a NaN reaching the gate.
    return W.fillna(fill).fillna(0.0).to_numpy(dtype=float)


def weather_fill(idx, labels_dir=None):
    """Per-column medians over the WHOLE training set, to be frozen in the bundle."""
    rows = []
    for race, _g in idx.groupby("race", sort=False):
        path = Path(labels_dir or REPO_ROOT / "data" / "labels") / f"labels_{race}.csv"
        if not path.exists():
            continue
        w = pd.read_csv(path)
        if "Rainfall" in w:
            w["Rainfall"] = (w["Rainfall"].astype(str).str.strip().str.lower()
                             .map({"true": 1.0, "false": 0.0}))
        rows.append(pd.DataFrame({c: pd.to_numeric(w.get(c), errors="coerce")
                                  for c in WEATHER_COLS}))
    allw = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=WEATHER_COLS)
    med = allw.median(numeric_only=True)
    return [float(med.get(c, 0.0)) if pd.notna(med.get(c, np.nan)) else 0.0
            for c in WEATHER_COLS]


def label_confidence(y):
    """
    Weight each frame by how much its gate label actually claims.

    W = 0.07 means ~1.4 of 20 drivers on inters. That is a statement about
    strategy, not about whether that asphalt is wet, yet the gate is scored on it
    as if it were certain. Full weight at W=0 and at W>=0.45; ramped through the
    ambiguous middle.
    """
    return np.where(y <= 0.001, 1.0, np.clip(np.asarray(y) / 0.45, 0.0, 1.0))


def fit_gate(X, y, train_idx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    m = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=3000, C=GATE_C, class_weight="balanced", random_state=0))
    m.fit(X[train_idx], (y[train_idx] > WATER).astype(int),
          logisticregression__sample_weight=label_confidence(y)[train_idx])
    return m


def fit_wet_head(X, y, groups, train_idx):
    """Ridge on water-positive frames only, alpha chosen inside the training fold."""
    from sklearn.model_selection import GroupKFold

    w = train_idx[y[train_idx] > WATER]
    best, best_mae = ALPHAS[0], np.inf
    for a in ALPHAS:
        errs = []
        for itr, ite in GroupKFold(n_splits=3).split(X[w], y[w], groups[w]):
            m = _fit(_pipeline(a), X[w][itr], y[w][itr], None)
            errs.append(np.abs(np.clip(m.predict(X[w][ite]), 0, 1) - y[w][ite]).mean())
        if np.mean(errs) < best_mae:
            best, best_mae = a, float(np.mean(errs))
    return _fit(_pipeline(best), X[w], y[w], None), best


def apply_ramp(gate_p, wet_pred, a, b):
    return np.clip(np.clip((gate_p - a) / max(b - a, 1e-9), 0, 1) * wet_pred, 0, 1)


def pick_ramp(X, y, groups, train_idx, select="mae", dry_fpr_max=0.05):
    """
    Choose (a, b) using only the training fold, via an inner 3-fold.

    The ramp is an OPERATING POINT, not a fitted parameter, so the criterion is a
    product decision rather than a statistical one:

      select=mae      minimise MAE. Best headline error, but it buys recall by
                      spending dry false positives -- 8.15% against a 6.72%
                      baseline.
      select=dry_fpr  minimise MAE subject to dry FPR staying under the cap. Use
                      this when "never tell me a dry track is wet" outranks
                      headline error, which for a track-condition UI it usually
                      does.

    Either way it is picked inside the training fold, never on the fold it will
    be scored on.
    """
    from sklearn.model_selection import GroupKFold

    from model.temporal import THRESH_DAMP

    n = len(train_idx)
    gp, wp = np.full(n, np.nan), np.full(n, np.nan)
    for itr, ite in GroupKFold(n_splits=3).split(X[train_idx], y[train_idx], groups[train_idx]):
        gi, wi = train_idx[itr], train_idx[ite]
        gp[ite] = fit_gate(X, y, gi).predict_proba(X[wi])[:, 1]
        head, _ = fit_wet_head(X, y, groups, gi)
        wp[ite] = np.clip(head.predict(X[wi]), 0, 1)

    yt = y[train_idx]
    dry = yt <= WATER
    scored = []
    for a, b in RAMP_GRID:
        p = apply_ramp(gp, wp, a, b)
        scored.append(((a, b), np.abs(p - yt).mean(), (p[dry] >= THRESH_DAMP).mean()))

    if select == "dry_fpr":
        ok = [s for s in scored if s[2] <= dry_fpr_max]
        if ok:
            return min(ok, key=lambda s: s[1])[0]
        return min(scored, key=lambda s: s[2])[0]   # nothing qualifies: take the cleanest
    return min(scored, key=lambda s: s[1])[0]


def report(y, pred, idx):
    from model.temporal import THRESH_DAMP, THRESH_WET

    def band(v):
        return np.where(v >= THRESH_WET, 2, np.where(v >= THRESH_DAMP, 1, 0))

    dry, hi = y <= WATER, y > 0.7
    wet = idx["state"].to_numpy() == "wet"
    out = {
        "mae": float(np.abs(pred - y).mean()),
        "r2": float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "wet_mae": float(np.abs(pred[wet] - y[wet]).mean()),
        "dry_fpr": float((pred[dry] >= THRESH_DAMP).mean()),
        "dry_mean_pred": float(pred[dry].mean()),
        "high_w_recall": float((pred[hi] >= 0.4).mean()),
        "band_accuracy": float((band(pred) == band(y)).mean()),
    }
    print("\n  nested out-of-fold (ramp chosen inside training folds only)")
    print(f"    MAE            {out['mae']:.4f}   (single-stage baseline 0.1677)")
    print(f"    R2             {out['r2']:.4f}   (baseline 0.3157)")
    print(f"    wet MAE        {out['wet_mae']:.4f}   (baseline 0.5388)")
    print(f"    dry FPR        {out['dry_fpr']*100:.2f}%  (baseline 6.72%)")
    print(f"    dry mean pred  {out['dry_mean_pred']:.4f}   (baseline 0.1252)")
    print(f"    high-W recall  {out['high_w_recall']*100:.1f}%   (baseline 54.7%)")
    print(f"    band accuracy  {out['band_accuracy']*100:.2f}%  (baseline 72.94%)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--allow-stale", action="store_true")
    ap.add_argument("--save", metavar="PATH", nargs="?",
                    const="model/w_head_weather.joblib",
                    help="refit on everything and save (default model/w_head_weather.joblib). "
                         "Does NOT touch model/w_head.joblib, which stays the no-weather fallback")
    ap.add_argument("--select", choices=["mae", "dry_fpr"], default="dry_fpr",
                    help="how to choose the ramp operating point inside each "
                         "training fold. 'dry_fpr' (default) minimises MAE "
                         "subject to dry false positives staying under --dry-fpr-max; "
                         "'mae' minimises MAE outright and spends dry FPR to do it")
    ap.add_argument("--dry-fpr-max", type=float, default=0.05)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    from sklearn.model_selection import GroupKFold

    X_img, idx = load(args.features)
    check_not_stale(idx, args.features, args.allow_stale)
    y = idx["W_smooth"].to_numpy(dtype=float)
    groups = pd.factorize(idx["race"])[0]
    Wx = weather_matrix(idx)
    X = np.hstack([X_img, Wx])
    print(f"  {len(X)} frames, {X_img.shape[1]} image dims + {Wx.shape[1]} weather "
          f"({', '.join(WEATHER_COLS)}), {idx['race'].nunique()} races")

    pred = np.full(len(y), np.nan)
    chosen = []
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
        a, b = pick_ramp(X, y, groups, tr, args.select, args.dry_fpr_max)
        chosen.append((a, b))
        gp = fit_gate(X, y, tr).predict_proba(X[te])[:, 1]
        head, _ = fit_wet_head(X, y, groups, tr)
        pred[te] = apply_ramp(gp, np.clip(head.predict(X[te]), 0, 1), a, b)
        print(f"    fold done, ramp a={a} b={b}", flush=True)

    assert not np.isnan(pred).any()
    metrics = report(y, pred, idx)
    print(f"\n    ramp per fold: {chosen}")

    if args.save:
        import joblib
        all_idx = np.arange(len(y))
        a, b = pick_ramp(X, y, groups, all_idx, args.select, args.dry_fpr_max)
        gate = fit_gate(X, y, all_idx)
        head, alpha = fit_wet_head(X, y, groups, all_idx)
        bundle = {
            "mode": "two_stage_weather",
            "gate": gate,
            "wet_head": head,
            "ramp": {"a": float(a), "b": float(b)},
            "water_threshold": WATER,
            "weather_cols": WEATHER_COLS,
            # Frozen so inference never re-derives it from a single race.
            "weather_fill": weather_fill(idx),
            "backbone": "facebook/dinov2-base",
            "image_dim": int(X_img.shape[1]),
            "feature_dim": int(X.shape[1]),
            "crop_left_frac": 0.18,
            "short_side": 256,
            "alpha": alpha,
            "grouping": "race",
            "ramp_selected_by": args.select,
            "n_train": int(len(X)),
            "n_races": int(idx["race"].nunique()),
            "cv": metrics,
            "note": "Optional weather-aware head. Concatenate weather in "
                    "weather_cols order onto the image embedding, gate with "
                    "`gate`, ramp, then multiply by `wet_head`. Requires session "
                    "weather; use model/w_head.joblib when it is unavailable.",
        }
        p = Path(args.save)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, p)
        print(f"\n  refit on all {len(X)} frames (ramp a={a} b={b}, alpha={alpha}) -> {p}")
        print("  model/w_head.joblib is untouched and remains the fallback.")


def selftest():
    """The ramp must be able to remove a floor that a plain regressor cannot."""
    rng = np.random.default_rng(0)
    n = 600
    y = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.5, 1.0, n))
    gate_p = np.clip((y > 0.05).astype(float) + rng.normal(0, 0.15, n), 0, 1)
    wet_pred = np.clip(0.13 + 0.37 * y + rng.normal(0, 0.05, n), 0, 1)

    floor_before = wet_pred[y <= 0.05].mean()
    floor_after = apply_ramp(gate_p, wet_pred, 0.5, 0.9)[y <= 0.05].mean()
    print(f"  dry-frame mean: {floor_before:.3f} -> {floor_after:.3f} after the ramp")
    assert floor_after < 0.5 * floor_before, "FAIL: the ramp did not remove the floor"

    wet = y > 0.7
    kept = apply_ramp(gate_p, wet_pred, 0.5, 0.9)[wet].mean()
    assert kept > 0.8 * wet_pred[wet].mean(), \
        "FAIL: the ramp suppressed confidently-wet frames, which is what it exists to avoid"
    print(f"  wet-frame mean held: {wet_pred[wet].mean():.3f} -> {kept:.3f}")
    print("\n  PASS -- the ramp kills the floor without flattening the wet end.")


if __name__ == "__main__":
    sys.exit(main())
