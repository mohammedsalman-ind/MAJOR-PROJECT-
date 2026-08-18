#!/usr/bin/env python3
"""
train_head.py  --  Step 3b. Fit a small regression head on the cached features.

Predicts W (wetness, 0-1) from one frame. The state machine in model/temporal.py
turns W over time into dry/damp/wet/drying/wetting; nothing here knows about
states except to report error broken down by them.

THE SPLIT IS THE WHOLE POINT
----------------------------
4,434 frames is not 4,434 observations. Aligned races were sampled every 1s from
continuous runs of broadcast, so a run of 24 frames is 24 pictures of the same
few seconds of one lap. Grouped into blocks (same race, <=2s apart) the dataset
is 1,170 units, and everything that is not 'dry' is 88 of them.

Split those frames at random and near-duplicates of the same broadcast second
land on both sides. The model recognises the shot rather than the weather, the
validation number comes out beautiful, and it measures nothing. So every split
here is GROUPED BY BLOCK. --show-leak fits the naive random-frame version too
and prints both, because the gap between them is the size of the lie.

Blocks rather than whole races: 'wet' exists in exactly 3 races and 8 blocks.
Holding out a race costs a third of the class; holding out blocks costs an
eighth and is just as leak-free.

Every frame is scored out-of-fold -- predicted by a model that never saw its
block -- so all 72 wet frames contribute to the reported error, rather than
whatever handful survives a single arbitrary holdout.

Usage
-----
    python scripts/train_head.py
    python scripts/train_head.py --show-leak
    python scripts/train_head.py --selftest
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))   # so `from model.temporal import ...` resolves

# dinov2-BASE, not -small. The small cache is a 4,544-frame extraction from an
# older run that predates the 2021 Belgian audit, so it still carries all 110
# Belgian frames -- including the 25 that show no road surface and were dropped
# because W=1.0 is a claim their pixels cannot support. Defaulting to it meant a
# bare `python scripts/train_head.py` silently trained on labels this repo has
# already rejected, and reported numbers not comparable to anything published.
# Keep -small only for reproducing the historical backbone comparison, explicitly
# via --features.
DEFAULT_FEATURES = "data/features/facebook__dinov2-base"

# Two consecutive samples this close together are the same run of broadcast.
# Aligned races sample at 1.0s, flat races at 10s, so this cleanly separates
# "same shot" from "different moment" without a per-race threshold.
BLOCK_GAP_S = 2.0

# Consecutive frames further apart than this in embedding space are a camera
# cut. 0.40 sits between the two measured populations (same-shot 0.135,
# different-shot 0.479) and puts 2021 Belgian at 32 shots over 105s -- ~3.3s
# each, which is how F1 broadcast actually cuts.
CUT_TH = 0.40
MERGE_TH = 0.25

ALPHAS = [1.0, 10.0, 100.0, 1000.0, 10000.0]
N_SPLITS = 5

# 3-class binning: maps W -> {low, mid, high} using the state machine's own
# thresholds. These ARE THRESH_DAMP and THRESH_WET from temporal.py; imported
# late (at use) to avoid a circular import at module load time.
CLASS_NAMES = ["low", "mid", "high"]

# Regularisation grid for the 3-class logistic head.
C_GRID = [0.01, 0.1, 1.0, 10.0]


def load(features_dir):
    d = Path(features_dir)
    X = np.load(d / "features.npy")
    idx = pd.read_csv(d / "index.csv")
    if len(X) != len(idx):
        raise SystemExit(f"features {len(X)} != index {len(idx)} -- re-run cache_features.py")
    return X, idx


def audited_out_frames():
    """
    (race, file) pairs a manual audit rejected -- frames whose label is a claim
    their pixels cannot support (no road surface anywhere in shot).

    Read from data/labels/audit_*.csv rather than hardcoded, so any future audit
    is picked up automatically.
    """
    out = set()
    for f in sorted((REPO_ROOT / "data" / "labels").glob("audit_*.csv")):
        d = pd.read_csv(f)
        if "verdict" not in d.columns:
            continue
        race = f.stem[len("audit_"):]
        out |= {(race, x) for x in d.loc[d["verdict"] == "drop", "file"]}
    return out


def check_not_stale(idx, features_dir, allow_stale):
    """
    Refuse to train on a feature cache that predates an audit.

    A cache built before an audit still contains the rejected frames, and nothing
    about using it looks wrong -- it runs, it prints numbers, and the numbers are
    not comparable to anything published. That failure mode has already cost this
    project twice (the generic oof_predictions.csv, and -small being the default),
    so it is an error rather than a warning.
    """
    bad = audited_out_frames()
    if not bad:
        return
    present = sum((r, f) in bad for r, f in zip(idx["race"], idx["file"]))
    if not present:
        return
    msg = (f"{features_dir} contains {present} frames that a manual audit rejected "
           f"(see data/labels/audit_*.csv). It was built before the audit, so it is "
           f"not comparable to any published number.")
    if allow_stale:
        print(f"  WARNING: {msg}\n  --allow-stale given; continuing anyway.")
        return
    raise SystemExit(
        f"\nSTALE FEATURE CACHE -- refusing to run.\n\n  {msg}\n\n"
        f"  Re-embed with:  python scripts/cache_features.py --model <backbone>\n"
        f"  Or pass --allow-stale to reproduce a historical result deliberately.\n")


def assign_blocks(idx, gap_s=BLOCK_GAP_S):
    """
    Label each frame with the contiguous run of broadcast it belongs to.

    Returns block ids aligned to idx's existing row order (the caller sorts if
    it wants to; we restore the original order before returning so features and
    labels stay paired).
    """
    order = idx.sort_values(["race", "video_time_s"]).index
    s = idx.loc[order]
    new = (s["race"] != s["race"].shift()) | (s["video_time_s"].diff() > gap_s)
    blocks = pd.Series(new.cumsum().to_numpy(), index=order)
    return blocks.reindex(idx.index).to_numpy()


def assign_shots(idx, X, gap_s=BLOCK_GAP_S, cut_th=CUT_TH, merge_th=MERGE_TH):
    """
    Blocks split at real camera cuts, not just at gaps in sampling.

    The gap rule alone badly over-merges. 2021 Belgian is 105 continuous
    seconds sampled every second, so it counts as ONE block -- while visibly
    containing wet pit lane, the safety car in spray, and trackside at Eau
    Rouge. Calibration: frames 10s apart (different shots by construction) sit
    at median cosine distance 0.479; frames 1s apart sit at 0.135. The two
    populations separate cleanly, so a threshold between them finds cuts.

    Over-splitting is the dangerous direction, not under-splitting. A false cut
    -- a car flashing past while the camera holds still -- breaks one real shot
    into two blocks, which can then land in different folds, which is exactly
    the leak this whole apparatus exists to prevent. So a second pass merges
    adjacent shots back together when their MEAN embeddings agree: a real cut
    changes the scene and stays changed, a transient returns to it.

    (In practice merge-back only reclaims ~3% of cuts, which is itself evidence
    that the cuts being found are real.)
    """
    order = idx.sort_values(["race", "video_time_s"]).index.to_numpy()
    Xn = X[order] / np.linalg.norm(X[order], axis=1, keepdims=True)
    race = idx["race"].to_numpy()[order]
    t = idx["video_time_s"].to_numpy()[order]

    same = race[1:] == race[:-1]
    dist = np.full(len(order), np.inf)
    dist[1:][same] = 1 - (Xn[1:][same] * Xn[:-1][same]).sum(axis=1)

    brk = np.zeros(len(order), dtype=bool)
    brk[0] = True
    brk[1:][same] = np.diff(t)[same] > gap_s
    brk[1:][~same] = True
    raw = np.cumsum(brk | (dist > cut_th))

    ids = np.unique(raw)
    means = {}
    for i in ids:
        v = Xn[raw == i].mean(axis=0)
        means[i] = v / np.linalg.norm(v)

    remap, cur = {}, 0
    for k, i in enumerate(ids):
        if k == 0:
            remap[i] = cur
            continue
        prev = ids[k - 1]
        contiguous = (race[raw == i][0] == race[raw == prev][-1]
                      and t[raw == i][0] - t[raw == prev][-1] <= gap_s)
        if contiguous and (1 - means[i] @ means[prev]) < merge_th:
            remap[i] = remap[prev]
        else:
            cur += 1
            remap[i] = cur

    shots = pd.Series([remap[i] for i in raw], index=order)
    return shots.reindex(idx.index).to_numpy()


def _pipeline(param, head="ridge"):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if head == "ridge":
        from sklearn.linear_model import Ridge
        return make_pipeline(StandardScaler(), Ridge(alpha=param))
    if head == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return make_pipeline(StandardScaler(), HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=param,
            l2_regularization=1.0, early_stopping=False, random_state=0))
    raise SystemExit(f"unknown head {head!r}")


def grid_for(head):
    return ALPHAS if head == "ridge" else [15]


def density_weights(y, n_bins=10):
    """
    Weight each frame by the inverse frequency of its W value.

    The target is 96.7% below 0.6 with spikes at 0 and 0.5, so plain least
    squares is minimised by hugging the dense region -- which is exactly what
    the first model did (predicting 0.38 where the truth was 0.93). This makes
    a rare W cost as much to get wrong as a common one.

    Note this deliberately trades overall MAE for balance across the range. If
    the headline MAE gets worse while the wet end gets better, that is the
    intended behaviour, not a regression -- see report_balanced().
    """
    b = np.clip((np.asarray(y) * n_bins).astype(int), 0, n_bins - 1)
    counts = np.bincount(b, minlength=n_bins).astype(float)
    w = 1.0 / np.maximum(counts[b], 1.0)
    return w / w.mean()


def _fit(model, X, y, w):
    if w is None:
        return model.fit(X, y)
    return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})


def oof_predict(X, y, groups, splitter, alphas=ALPHAS, head="ridge", weights=None):
    """
    Out-of-fold predictions, with the hyperparameter chosen inside each
    training fold.

    Picking it on the outer fold would be scoring on the answers -- small here,
    but this whole script exists to produce a number worth believing.

    Also returns per-fold MAE. With only 36 race groups the fold-to-fold spread
    is wide, and a config that wins by less than that spread has not won.
    """
    from sklearn.model_selection import GroupKFold

    pred = np.full(len(y), np.nan)
    chosen, fold_mae = [], []
    for tr, te in splitter.split(X, y, groups):
        w_tr = None if weights is None else weights[tr]

        best = alphas[0]
        if len(alphas) > 1:
            inner, best_mae = GroupKFold(n_splits=3), np.inf
            for a in alphas:
                errs = []
                for itr, ite in inner.split(X[tr], y[tr], groups[tr]):
                    m = _fit(_pipeline(a, head), X[tr][itr], y[tr][itr],
                             None if w_tr is None else w_tr[itr])
                    errs.append(np.abs(np.clip(m.predict(X[tr][ite]), 0, 1)
                                       - y[tr][ite]).mean())
                if np.mean(errs) < best_mae:
                    best, best_mae = a, np.mean(errs)
        chosen.append(best)

        m = _fit(_pipeline(best, head), X[tr], y[tr], w_tr)
        pred[te] = np.clip(m.predict(X[te]), 0, 1)
        fold_mae.append(np.abs(pred[te] - y[te]).mean())

    assert not np.isnan(pred).any(), "some rows never landed in a test fold"
    return pred, chosen, np.array(fold_mae)


def bin_W(y):
    """W -> 0 (low), 1 (mid), 2 (high) using the state machine's own thresholds."""
    from model.temporal import THRESH_DAMP, THRESH_WET
    return np.where(y >= THRESH_WET, 2, np.where(y >= THRESH_DAMP, 1, 0))


def oof_classify3(X, y_cls, groups, splitter, C_grid=C_GRID):
    """
    Out-of-fold 3-class classification with grouped splits.

    Returns predicted class labels, predicted class probabilities (n x 3),
    and per-fold accuracy.

    The hyperparameter (C) is tuned inside each training fold, same as the
    regression path — scoring on the outer fold would be grading yourself.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pred_cls = np.full(len(y_cls), -1, dtype=int)
    pred_proba = np.full((len(y_cls), 3), np.nan)
    chosen, fold_acc = [], []

    for tr, te in splitter.split(X, y_cls, groups):
        best_C, best_acc = C_grid[0], -1
        if len(C_grid) > 1:
            inner = GroupKFold(n_splits=3)
            for c in C_grid:
                accs = []
                for itr, ite in inner.split(X[tr], y_cls[tr], groups[tr]):
                    m = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            max_iter=3000,
                            C=c, class_weight="balanced", random_state=0))
                    m.fit(X[tr][itr], y_cls[tr][itr])
                    accs.append((m.predict(X[tr][ite]) == y_cls[tr][ite]).mean())
                if np.mean(accs) > best_acc:
                    best_C, best_acc = c, np.mean(accs)
        chosen.append(best_C)

        m = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                C=best_C, class_weight="balanced", random_state=0))
        m.fit(X[tr], y_cls[tr])
        pred_cls[te] = m.predict(X[te])
        pred_proba[te] = m.predict_proba(X[te])
        fold_acc.append((pred_cls[te] == y_cls[te]).mean())

    assert (pred_cls >= 0).all(), "some rows never landed in a test fold"
    return pred_cls, pred_proba, chosen, np.array(fold_acc)


def report_classify3(y_cls, pred_cls, pred_proba, y_W, idx, blocks):
    """
    Print everything that matters for the 3-class model.

    Key numbers:
    - Confusion matrix: where are misclassifications going?
    - Per-class recall: the headline for 'high' (wet) is the number to beat.
    - Macro F1: balanced across classes.
    - Reconstructed W: probability-weighted midpoint, so the state machine can
      still consume a continuous signal.
    """
    from model.temporal import THRESH_DAMP, THRESH_WET

    names = CLASS_NAMES
    n_cls = len(names)

    # ---- confusion matrix ----
    print("\n    confusion matrix (rows = true, cols = predicted):")
    print(f"      {'':>8}", end="")
    for n in names:
        print(f"{n:>8}", end="")
    print()
    for i, tn in enumerate(names):
        row = [(pred_cls[y_cls == i] == j).sum() for j in range(n_cls)]
        print(f"      {tn:>8}", end="")
        for v in row:
            print(f"{v:>8}", end="")
        print()

    # ---- per-class recall + precision ----
    print(f"\n      {'class':<8}{'n':>6}{'recall':>9}{'precision':>11}{'F1':>8}")
    recalls, f1s = [], []
    for i, n in enumerate(names):
        tp = ((pred_cls == i) & (y_cls == i)).sum()
        fn = ((pred_cls != i) & (y_cls == i)).sum()
        fp = ((pred_cls == i) & (y_cls != i)).sum()
        rec = tp / max(tp + fn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        recalls.append(rec)
        f1s.append(f1)
        print(f"      {n:<8}{(y_cls == i).sum():>6}{rec*100:>8.1f}%{prec*100:>10.1f}%{f1*100:>7.1f}%")

    macro_f1 = np.mean(f1s)
    macro_rec = np.mean(recalls)
    acc = (pred_cls == y_cls).mean()
    majority = max((y_cls == i).sum() for i in range(n_cls)) / len(y_cls)
    print(f"\n      overall accuracy:  {acc*100:.1f}%")
    print(f"      majority baseline: {majority*100:.1f}%  <- beat this or nothing was learned")
    print(f"      macro recall:     {macro_rec*100:.1f}%")
    print(f"      macro F1:         {macro_f1*100:.1f}%")

    # ---- reconstructed W from class probabilities ----
    # Midpoints of each bin: low=[0, 0.3) -> 0.15, mid=[0.3, 0.7) -> 0.50, high=[0.7, 1.0] -> 0.85
    midpoints = np.array([THRESH_DAMP / 2, (THRESH_DAMP + THRESH_WET) / 2,
                          (THRESH_WET + 1.0) / 2])
    W_recon = pred_proba @ midpoints

    mae_recon = np.abs(W_recon - y_W).mean()
    r2_recon = 1 - ((W_recon - y_W)**2).sum() / ((y_W - y_W.mean())**2).sum()
    print("\n    reconstructed W (from class probabilities x midpoints):")
    print(f"      MAE {mae_recon:.4f}   R2 {r2_recon:.3f}")

    print("\n      error by state:")
    print(f"      {'state':<9}{'n':>6}{'blocks':>8}{'MAE':>9}{'mean recon':>12}{'mean true':>11}")
    for st in ["dry", "damp", "wetting", "drying", "wet"]:
        m = idx["state"].to_numpy() == st
        if not m.any():
            continue
        print(f"      {st:<9}{m.sum():>6}{len(np.unique(blocks[m])):>8}"
              f"{np.abs(W_recon[m] - y_W[m]).mean():>9.4f}{W_recon[m].mean():>12.3f}{y_W[m].mean():>11.3f}")

    # ---- the critical comparison: high-W frames ----
    hi = y_W > 0.6
    if hi.any():
        print(f"\n      top of range (W>0.6, {hi.sum()} frames): "
              f"recon MAE {np.abs(W_recon[hi] - y_W[hi]).mean():.4f}, "
              f"mean recon {W_recon[hi].mean():.3f} vs true {y_W[hi].mean():.3f}")

    return acc, macro_f1, mae_recon, W_recon


def report_balanced(y, pred, n_bins=10):
    """
    MAE averaged over equally-spaced W bins rather than over frames.

    Plain MAE is dominated by the 2,416 dry frames, so a model can improve it
    while getting worse at everything that matters. This weights each part of
    the range equally, which is the number to optimise if you care about the
    wet end -- and it is the number density weighting is trying to move.
    """
    b = np.clip((np.asarray(y) * n_bins).astype(int), 0, n_bins - 1)
    per = [np.abs(pred[b == i] - y[b == i]).mean() for i in range(n_bins) if (b == i).any()]
    return float(np.mean(per))


def report_accuracy(y, pred):
    """
    Accuracy-shaped numbers, because MAE is not intuitive.

    Two kinds. First, how often the predicted W lands within a tolerance of the
    truth. Second -- the one that actually matters downstream -- whether the
    prediction falls in the right BAND, using the same THRESH_WET / THRESH_DAMP
    the state machine uses. The band is what the pipeline consumes, so getting
    the band right is closer to what "working" means than any MAE.

    Band accuracy is reported both plain and macro-averaged. Plain accuracy is
    flattered by dry being 53% of the data -- always guessing 'dry' scores 53%.
    """
    from model.temporal import THRESH_DAMP, THRESH_WET

    def band(v):
        return np.where(v >= THRESH_WET, "wet", np.where(v >= THRESH_DAMP, "damp", "dry"))

    print("\n    W within tolerance of truth:")
    for tol in (0.05, 0.10, 0.20, 0.30):
        print(f"      +/-{tol:.2f} : {(np.abs(pred - y) <= tol).mean() * 100:>5.1f}%")

    tb, pb = band(y), band(pred)
    acc = (tb == pb).mean()
    print(f"\n    band accuracy (dry / damp / wet, thresholds {THRESH_DAMP}/{THRESH_WET}):")
    print(f"      overall        : {acc * 100:.1f}%")
    names, counts = np.unique(tb, return_counts=True)
    top = names[np.argmax(counts)]
    majority = counts.max() / len(tb)
    print(f"      always-guess-'{top}' baseline: "
          f"{majority * 100:.1f}%   <- beat this or nothing was learned")

    per = []
    print(f"      {'band':<6}{'n':>6}{'recall':>9}{'predicted as':>32}")
    for b in ["dry", "damp", "wet"]:
        m = tb == b
        if not m.any():
            continue
        rec = (pb[m] == b).mean()
        per.append(rec)
        mix = ", ".join(f"{k} {v}" for k, v in
                        pd.Series(pb[m]).value_counts().items())
        print(f"      {b:<6}{m.sum():>6}{rec * 100:>8.1f}%{mix:>32}")
    print(f"      macro-average recall: {np.mean(per) * 100:.1f}%  "
          f"(equal weight per band -- the honest headline)")
    return acc, float(np.mean(per))


def report(y, pred, idx, title):
    mae = np.abs(pred - y).mean()
    rmse = np.sqrt(((pred - y) ** 2).mean())
    ss = 1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"\n  {title}")
    print(f"    MAE {mae:.4f}   RMSE {rmse:.4f}   R2 {ss:.3f}")
    return mae


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--show-leak", action="store_true",
                    help="also fit with a random frame split, to size the leakage")
    ap.add_argument("--diagnose", action="store_true",
                    help="can the features separate wet at all, and is it wetness "
                         "or venue? Skips the regression.")
    # Default is the strictest of the three on purpose. shot/gap both leave
    # other footage from the same session in training, and both score better
    # for exactly that reason -- 0.167 / 0.175 / 0.184 as grouping coarsens.
    # 'race' is the only one that answers the question deployment asks.
    ap.add_argument("--blocks", choices=["race", "gap", "shot"], default="race",
                    help="grouping for the split. 'shot' = camera cuts; 'gap' = "
                         "sampling-gap rule (over-merges); 'race' = whole sessions, "
                         "which is the only one that answers 'will this work on a "
                         "race it has never seen'")
    ap.add_argument("--filter", action="store_true",
                    help="keep only frames shot_filter.py judged to show track "
                         "surface. NOTE this changes the evaluation set too, so "
                         "the resulting MAE is not comparable to an unfiltered run")
    ap.add_argument("--mode", choices=["regress", "classify3"], default="regress",
                    help="'regress' = ridge/hgb on W (default, backward compat). "
                         "'classify3' = logistic regression on low/mid/high bins "
                         "using the state machine thresholds (THRESH_DAMP=0.3, "
                         "THRESH_WET=0.7). class_weight='balanced' gives each bin "
                         "equal training signal regardless of count.")
    ap.add_argument("--head", choices=["ridge", "hgb"], default="ridge")
    ap.add_argument("--weight", choices=["none", "density"], default="none",
                    help="'density' upweights rare W values; trades headline MAE "
                         "for balance across the range")
    ap.add_argument("--save", metavar="PATH", nargs="?", const="model/w_head.joblib",
                    help="after evaluating, refit on ALL the data and save a "
                         "usable model (default model/w_head.joblib)")
    ap.add_argument("--allow-stale", action="store_true",
                    help="run even if the feature cache still contains frames a "
                         "manual audit rejected. Only for deliberately reproducing "
                         "a historical result -- the numbers are not comparable to "
                         "anything published")
    ap.add_argument("--out", metavar="PATH",
                    help="where to write the out-of-fold predictions. Default is "
                         "derived from the run's own configuration, so a filtered "
                         "and an unfiltered run can never overwrite each other")
    ap.add_argument("--sweep", action="store_true",
                    help="run every head x weight combination and rank them")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    # Output names encode the two things that make two runs incomparable: whether
    # the shot filter was applied, and which head produced them. They used to be
    # a single generic `oof_predictions.csv`, so an unfiltered run silently
    # replaced a filtered one and the next reader compared numbers measured on
    # different subsets. That happened twice. Naming makes it impossible.
    def default_out():
        subset = "filtered" if args.filter else "unfiltered"
        stem = "oof_classify3" if args.mode == "classify3" else "oof_predictions"
        return Path(args.features) / f"{stem}_{subset}.csv"

    from sklearn.model_selection import GroupKFold, KFold

    X, idx = load(args.features)
    check_not_stale(idx, args.features, args.allow_stale)

    if args.filter:
        f = Path(args.features) / "shot_filter.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing -- run scripts/shot_filter.py first")
        keep = pd.read_csv(f)
        if len(keep) != len(idx) or keep["file"].tolist() != idx["file"].tolist():
            raise SystemExit(f"{f} does not line up with the current index; re-run "
                             "shot_filter.py after re-embedding")
        m = keep["keep"].to_numpy(dtype=bool)
        print(f"  shot filter: keeping {m.sum()}/{len(m)} frames ({m.mean() * 100:.1f}%)")
        X, idx = X[m], idx[m].reset_index(drop=True)

    y = idx["W_smooth"].to_numpy(dtype=float)
    if args.blocks == "shot":
        blocks = assign_shots(idx, X)
    elif args.blocks == "race":
        blocks = pd.factorize(idx["race"])[0]
    else:
        blocks = assign_blocks(idx)

    print(f"  {len(X)} frames, {X.shape[1]}-dim, {len(np.unique(blocks))} "
          f"{args.blocks}-blocks, {idx['race'].nunique()} races")
    print(f"  W: mean {y.mean():.3f}  median {np.median(y):.3f}  >0.6 in {(y > 0.6).sum()} frames")

    if args.diagnose:
        diagnose(X, idx, blocks)
        return

    # ---- 3-CLASS CLASSIFIER MODE -------------------------------------------
    if args.mode == "classify3":
        y_cls = bin_W(y)
        print(f"\n  3-class mode: low (<0.3) {(y_cls==0).sum()}, "
              f"mid (0.3-0.7) {(y_cls==1).sum()}, "
              f"high (>=0.7) {(y_cls==2).sum()}")
        majority = max((y_cls == i).sum() for i in range(3)) / len(y_cls)
        print(f"  majority baseline: {majority*100:.1f}%")

        pred_cls, pred_proba, chosen, fold_acc = oof_classify3(
            X, y_cls, blocks, GroupKFold(n_splits=N_SPLITS))

        print(f"\n  {args.blocks.upper()}-grouped {N_SPLITS}-fold "
              f"(mode=classify3, class_weight=balanced)")
        print(f"    per-fold accuracy {np.round(fold_acc*100, 1).tolist()}  "
              f"(spread +/-{fold_acc.std()*100:.1f}%)")
        print(f"    hyperparam C per fold: {chosen}")

        acc, macro_f1, mae_recon, W_recon = report_classify3(
            y_cls, pred_cls, pred_proba, y, idx, blocks)

        # ---- also report the regression-equivalent band accuracy for
        #      apples-to-apples comparison with the regress mode. ----
        print("\n    --- comparison with regress mode (band accuracy) ---")
        report_accuracy(y, W_recon)

        # ---- write predictions ----
        out = idx[["race", "file", "state", "W_smooth", "video_time_s"]].copy()
        out["block"] = blocks
        out["pred_class"] = [CLASS_NAMES[c] for c in pred_cls]
        out["W_recon"] = W_recon
        for i, n in enumerate(CLASS_NAMES):
            out[f"p_{n}"] = pred_proba[:, i]
        dest = Path(args.out) if args.out else default_out()
        out.to_csv(dest, index=False)
        print(f"\n  wrote {dest}")

        if args.save:
            import joblib
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import GroupKFold
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            best_C, best_acc = C_GRID[0], -1
            for c in C_GRID:
                accs = []
                for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y_cls, blocks):
                    m = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(
                            max_iter=3000,
                            C=c, class_weight="balanced", random_state=0))
                    m.fit(X[tr], y_cls[tr])
                    accs.append((m.predict(X[te]) == y_cls[te]).mean())
                if np.mean(accs) > best_acc:
                    best_C, best_acc = c, np.mean(accs)

            final = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=3000,
                    C=best_C, class_weight="balanced", random_state=0))
            final.fit(X, y_cls)
            from model.temporal import THRESH_DAMP, THRESH_WET
            bundle = {
                "model": final,
                "mode": "classify3",
                "classes": CLASS_NAMES,
                "thresholds": {"damp": THRESH_DAMP, "wet": THRESH_WET},
                "midpoints": [THRESH_DAMP / 2, (THRESH_DAMP + THRESH_WET) / 2,
                              (THRESH_WET + 1.0) / 2],
                "backbone": Path(args.features).name.replace("__", "/"),
                "feature_dim": int(X.shape[1]),
                "features": "DINOv2 CLS token concatenated with mean of patch tokens",
                "crop_left_frac": 0.18,
                "short_side": 256,
                "shot_filtered": bool(args.filter),
                "n_train": int(len(X)),
                "n_races": int(idx["race"].nunique()),
                "cv_accuracy": float(acc),
                "cv_macro_f1": float(macro_f1),
                "cv_mae_recon": float(mae_recon),
                "note": "Predicts low/mid/high class. Use midpoints and predict_proba "
                        "to reconstruct W, then feed to model.temporal.derive_temporal.",
            }
            p = Path(args.save)
            p.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(bundle, p)
            print(f"\n  refit on all {len(X)} frames (C={best_C}) -> {p}")
        return

    # ---- REGRESSION MODE (original, unchanged below this line) -------------

    # ---- baselines. Any model has to beat these to have done anything. -----
    print("\n  baselines")
    print(f"    predict train mean : MAE {np.abs(y - y.mean()).mean():.4f}")
    print(f"    predict 0.0        : MAE {np.abs(y).mean():.4f}")

    if args.sweep:
        print(f"\n  sweep, {args.blocks}-grouped {N_SPLITS}-fold "
              f"(+/- is spread across folds, not a confidence interval)")
        print(f"    {'head':<7}{'weight':<9}{'MAE':>18}{'balanced MAE':>15}"
              f"{'R2':>8}{'wet MAE':>10}{'wet pred':>10}")
        wet = y > 0.8
        for head in ["ridge", "hgb"]:
            for wname in ["none", "density"]:
                w = None if wname == "none" else density_weights(y)
                p, _, fm = oof_predict(X, y, blocks, GroupKFold(n_splits=N_SPLITS),
                                       alphas=grid_for(head), head=head, weights=w)
                mae = np.abs(p - y).mean()
                r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                print(f"    {head:<7}{wname:<9}{mae:>10.4f} +/-{fm.std():<5.3f}"
                      f"{report_balanced(y, p):>15.4f}{r2:>8.3f}"
                      f"{np.abs(p[wet] - y[wet]).mean():>10.4f}{p[wet].mean():>10.3f}")
        print(f"\n    baseline: predict 0.0 -> MAE {np.abs(y).mean():.4f}, "
              f"balanced MAE {report_balanced(y, np.zeros_like(y)):.4f}")
        return

    w = None if args.weight == "none" else density_weights(y)
    pred, chosen, fold_mae = oof_predict(X, y, blocks, GroupKFold(n_splits=N_SPLITS),
                                         alphas=grid_for(args.head), head=args.head,
                                         weights=w)
    mae_block = report(y, pred, idx,
                       f"{args.blocks.upper()}-grouped {N_SPLITS}-fold "
                       f"(head={args.head}, weight={args.weight})")
    print(f"    per-fold MAE {np.round(fold_mae, 4).tolist()}  (spread +/-{fold_mae.std():.3f})")
    print(f"    balanced MAE (equal weight per W bin): {report_balanced(y, pred):.4f}")
    print(f"    hyperparam per fold: {chosen}")

    print("\n    error by state (out-of-fold, every frame scored by a model "
          "that never saw its block):")
    print(f"      {'state':<9}{'n':>6}{'blocks':>8}{'MAE':>9}{'mean pred':>11}{'mean true':>11}")
    for st in ["dry", "damp", "wetting", "drying", "wet"]:
        m = idx["state"].to_numpy() == st
        if not m.any():
            continue
        print(f"      {st:<9}{m.sum():>6}{len(np.unique(blocks[m])):>8}"
              f"{np.abs(pred[m] - y[m]).mean():>9.4f}{pred[m].mean():>11.3f}{y[m].mean():>11.3f}")

    report_accuracy(y, pred)

    hi = y > 0.6
    print(f"\n    the top of the range (W>0.6, {hi.sum()} frames): "
          f"MAE {np.abs(pred[hi] - y[hi]).mean():.4f}, "
          f"mean prediction {pred[hi].mean():.3f} against true {y[hi].mean():.3f}")

    if args.show_leak:
        leak, _, _ = oof_predict(X, y, np.arange(len(y)),
                                 KFold(n_splits=N_SPLITS, shuffle=True, random_state=0))
        mae_leak = report(y, leak, idx, f"RANDOM frame {N_SPLITS}-fold (LEAKY -- do not believe)")
        print(f"\n  leakage inflates the score by {(1 - mae_leak / mae_block) * 100:.0f}% "
              f"({mae_block:.4f} -> {mae_leak:.4f} MAE)")

    out = idx[["race", "file", "state", "W_smooth", "video_time_s"]].copy()
    out["block"] = blocks
    out["W_pred_oof"] = pred
    dest = Path(args.out) if args.out else default_out()
    out.to_csv(dest, index=False)
    print(f"\n  wrote {dest}")

    if args.save:
        import joblib
        from sklearn.model_selection import GroupKFold

        # The cross-validation above measured the METHOD. The model people
        # actually run is refit on everything -- more data, and no fold is being
        # held back. Its honest expected error is the CV number above; it cannot
        # be re-measured on data it has now seen.
        best, best_mae = grid_for(args.head)[0], np.inf
        if len(grid_for(args.head)) > 1:
            for a in grid_for(args.head):
                errs = []
                for tr, te in GroupKFold(n_splits=N_SPLITS).split(X, y, blocks):
                    m = _fit(_pipeline(a, args.head), X[tr], y[tr],
                             None if w is None else w[tr])
                    errs.append(np.abs(np.clip(m.predict(X[te]), 0, 1) - y[te]).mean())
                if np.mean(errs) < best_mae:
                    best, best_mae = a, float(np.mean(errs))

        final = _fit(_pipeline(best, args.head), X, y, w)
        bundle = {
            "model": final,
            "backbone": Path(args.features).name.replace("__", "/"),
            "feature_dim": int(X.shape[1]),
            "features": "DINOv2 CLS token concatenated with mean of patch tokens",
            "crop_left_frac": 0.18,
            "short_side": 256,
            "head": args.head,
            "alpha": best,
            "weight": args.weight,
            "grouping": args.blocks,
            "shot_filtered": bool(args.filter),
            "n_train": int(len(X)),
            "n_races": int(idx["race"].nunique()),
            "cv_mae": float(mae_block),
            "cv_r2": float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "note": "Predicts W in [0,1] from one frame. Feed W over time to "
                    "model.temporal.derive_temporal for dry/damp/wet/drying/wetting.",
        }
        p = Path(args.save)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, p)
        print(f"\n  refit on all {len(X)} frames (alpha={best}) -> {p}")
        print(f"  bundle records backbone={bundle['backbone']}, crop={bundle['crop_left_frac']}, "
              f"cv_mae={bundle['cv_mae']:.4f}")


# --------------------------------------------------------------------------
# DIAGNOSTIC:  is the signal there at all, and is it wetness or is it venue?
# --------------------------------------------------------------------------


def _oof_proba(X, y_bin, groups, splitter):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    p = np.full(len(y_bin), np.nan)
    for tr, te in splitter.split(X, y_bin, groups):
        if len(np.unique(y_bin[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=0.1,
                                             class_weight="balanced"))
        m.fit(X[tr], y_bin[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def diagnose(X, idx, blocks):
    """
    The regression head never predicts the top of the range. Two very different
    reasons that could be true, and they imply opposite next moves:

      (a) the loss shape -- 96.7% of the target sits below 0.6, so hugging the
          middle minimises error even though the features know better; or
      (b) the features simply do not separate wet asphalt from dry asphalt.

    Ask directly: can a classifier find wet at all? High AUC means (a) and
    reweighting is worth doing. Chance means (b) and reweighting is wasted.

    Then the harder question. 'wet' lives in 3 races at 3 circuits, so a
    classifier can score well by recognising Hockenheim, Istanbul and Monaco
    rather than by recognising water. Leave-one-wet-race-out answers that: train
    with two of them, test on the third. If AUC survives, it is wetness. If it
    collapses, the model learned the venue and will not generalise to rain
    anywhere else.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold

    y = idx["W_smooth"].to_numpy(dtype=float)
    race = idx["race"].to_numpy()

    print("\n  === Is the signal in the features? (block-grouped, out-of-fold) ===")
    print(f"    {'target':<22}{'pos':>6}{'AUC':>8}{'AP':>8}{'AP base':>9}")
    targets = {
        "wet  (W > 0.8)": y > 0.8,
        "wet-ish (W > 0.5)": y > 0.5,
        "any moisture (W>.05)": y > 0.05,
    }
    aucs = {}
    for name, yb in targets.items():
        p = _oof_proba(X, yb.astype(int), blocks, GroupKFold(n_splits=N_SPLITS))
        ok = ~np.isnan(p)
        auc = roc_auc_score(yb[ok], p[ok])
        ap = average_precision_score(yb[ok], p[ok])
        aucs[name] = auc
        print(f"    {name:<22}{yb.sum():>6}{auc:>8.3f}{ap:>8.3f}{yb.mean():>9.3f}")

    print("\n  === Is it wetness, or is it the venue? (leave-one-wet-race-out) ===")
    wet = y > 0.8
    wet_races = sorted(set(race[wet]))
    print(f"    wet exists in {len(wet_races)} races: {', '.join(wet_races)}")
    print(f"    {'held-out race':<24}{'wet':>5}{'other':>7}{'AUC':>8}")
    held = []
    for r in wet_races:
        te = race == r
        tr = ~te
        if len(np.unique(wet[tr])) < 2 or len(np.unique(wet[te])) < 2:
            print(f"    {r:<24}  (skipped -- one class only)")
            continue
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=2000, C=0.1,
                                             class_weight="balanced"))
        m.fit(X[tr], wet[tr].astype(int))
        p = m.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(wet[te].astype(int), p)
        held.append(auc)
        print(f"    {r:<24}{wet[te].sum():>5}{(~wet[te]).sum():>7}{auc:>8.3f}")

    if held:
        print(f"\n    mean held-out-circuit AUC {np.mean(held):.3f}  "
              f"vs {aucs['wet  (W > 0.8)']:.3f} when wet circuits are seen in training")
        print("    (0.5 is chance. A large drop means the model learned the track, "
              "not the water.)")


# --------------------------------------------------------------------------
# SELF TEST
# --------------------------------------------------------------------------


def selftest():
    """
    Prove the grouped split actually blocks leakage.

    Build features that carry ONLY block identity -- every frame in a block
    shares one random signature, and the label is a property of the block. A
    frame-level split can memorise the signature and score near-perfectly. A
    block-grouped split has never seen the block, so it can do no better than
    predicting the mean. If the grouped number comes out good, the grouping is
    not doing its job.
    """
    from sklearn.model_selection import GroupKFold, KFold

    print("Self-test: does grouping by block actually prevent leakage?\n")

    rng = np.random.default_rng(0)
    n_blocks, per_block, dim = 60, 12, 32
    sig = rng.normal(size=(n_blocks, dim))
    y_block = rng.uniform(0, 1, size=n_blocks)

    X = np.repeat(sig, per_block, axis=0) + rng.normal(scale=0.01, size=(n_blocks * per_block, dim))
    y = np.repeat(y_block, per_block)
    blocks = np.repeat(np.arange(n_blocks), per_block)

    idx = pd.DataFrame({
        "race": "synthetic",
        "video_time_s": np.arange(len(y), dtype=float),
        "state": "dry",
        "W_smooth": y,
    })

    grouped, _, _ = oof_predict(X, y, blocks, GroupKFold(n_splits=5), alphas=[0.1, 1.0])
    leaky, _, _ = oof_predict(X, y, np.arange(len(y)),
                              KFold(n_splits=5, shuffle=True, random_state=0),
                              alphas=[0.1, 1.0])

    mae_grouped = report(y, grouped, idx, "grouped by block")
    mae_leaky = report(y, leaky, idx, "random frame split")
    mae_mean = np.abs(y - y.mean()).mean()
    print(f"\n  predicting the mean would give MAE {mae_mean:.4f}")

    # Assert the RELATIONSHIP, not absolute values: ridge regularisation caps
    # how completely the leaky split can memorise, so "near zero error" is the
    # wrong bar. What matters is that the shortcut pays, and that grouping
    # denies it.
    assert mae_leaky < 0.6 * mae_grouped, \
        f"FAIL: random split scored {mae_leaky:.4f} vs grouped {mae_grouped:.4f} -- " \
        "the shortcut should be worth far more than that; is the fixture wrong?"
    assert mae_grouped > 0.8 * mae_mean, \
        f"FAIL: grouped split scored {mae_grouped:.4f} against a mean-baseline of " \
        f"{mae_mean:.4f} -- it is learning something about blocks it never saw, so it leaks"

    # And the block assignment itself has to find the right boundaries.
    probe = pd.DataFrame({
        "race": ["a", "a", "a", "a", "b", "b"],
        "video_time_s": [0.0, 1.0, 2.0, 90.0, 0.0, 1.0],
    })
    got = assign_blocks(probe)
    assert len(np.unique(got)) == 3, f"FAIL: expected 3 blocks, got {np.unique(got)}"
    assert got[0] == got[1] == got[2] != got[3], "FAIL: 1s-apart frames split apart"
    assert got[4] != got[3], "FAIL: a race boundary did not start a new block"
    print("  block assignment: 6 frames -> 3 blocks, race boundary respected")

    # Shot splitting: same 6 frames, but frames 1 and 2 are a different scene.
    # The gap rule cannot see that; assign_shots must.
    Xs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0],
                   [1.0, 0.0], [1.0, 0.0]])
    shots = assign_shots(probe, Xs)
    assert shots[0] == shots[1], "FAIL: identical consecutive frames were cut apart"
    assert shots[1] != shots[2], "FAIL: a hard scene change was not detected as a cut"
    assert len(np.unique(shots)) == 4, \
        f"FAIL: expected 4 shots (2 scenes in race a, gap, race b), got {np.unique(shots)}"
    print("  shot assignment:  same 6 frames -> 4 shots, scene change detected")

    print("\n  PASS -- grouping by block denies the model the shortcut, and the "
          "leaky split proves the shortcut was there to take.")


if __name__ == "__main__":
    sys.exit(main())
