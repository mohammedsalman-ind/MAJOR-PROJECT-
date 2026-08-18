#!/usr/bin/env python3
"""
rscd_probe.py  --  Does a wet/dry boundary learned on road photos transfer to
                   F1 broadcast frames?

The question this answers
-------------------------
The model is blind to wet: 3.6% recall, 7 frames out of 195. The sweep showed
capacity, loss shape and model class are all spent, which leaves the features.
RSCD (1M dashcam road images, labelled dry / wet / water) is the obvious source
of features that actually know what water looks like -- but it is dashcam
footage of public roads, and this is broadcast telephoto of a circuit. If that
domain gap is fatal, there is no point training on it.

So: embed a balanced asphalt sample of RSCD with THE SAME dinov2-base backbone
already used for the F1 frames, fit a linear dry/wet/water probe on it, and
apply that probe to the F1 frames it has never seen. Same feature space, so the
only thing being tested is whether the decision boundary carries across.

A linear probe is a floor, not a ceiling. If it transfers at all, a fine-tune on
RSCD would transfer better. If it lands at chance, the domain gap is real and
fine-tuning is a gamble.

What to compare against
-----------------------
An in-domain probe trained on F1's own labels (train_head.py --diagnose) scores
AUC 0.818 for W>0.5 and 0.629 for W>0.8. Those are the marks to beat -- or, more
honestly, to get anywhere near.

The second question
-------------------
W is derived from tyre choice, not water (see CONTEXT.md §7.5 -- Suzuka's
flooded opening laps are labelled 0.5 because the field gambled on inters). A
probe supervised on water directly gives an independent read. Where it disagrees
with W, the disagreement should cluster on races where the teams under-tyred --
which is a testable prediction, not a story.

Usage
-----
    python scripts/rscd_probe.py
    python scripts/rscd_probe.py --rscd data/rscd_sample --limit 300
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

F1_FEATURES = "data/features/facebook__dinov2-base"
MODEL = "facebook/dinov2-base"

# RSCD's three moisture levels placed on the same 0-1 scale W uses, so the probe
# can emit a directly comparable number. 'wet' is a damp/greasy surface, 'water'
# is standing water -- which is what F1 calls full-wet conditions.
WETNESS = {"dry": 0.0, "wet": 0.5, "water": 1.0}


def load_rscd(root, limit=None):
    rows = []
    for p in sorted(Path(root).rglob("*.jpg")):
        parts = p.stem.split("-")
        # asphalt only: a circuit has no gravel, mud or concrete, and a probe
        # trained on those learns to discriminate surfaces F1 never shows.
        if len(parts) >= 3 and parts[1] in WETNESS and parts[2] == "asphalt":
            rows.append({"path": str(p), "moisture": parts[1]})
    if not rows:
        raise SystemExit(f"no labelled RSCD jpgs under {root}")
    df = pd.DataFrame(rows)
    if limit:
        df = df.groupby("moisture", group_keys=False).head(limit)
    return df.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rscd", default="data/rscd_sample")
    ap.add_argument("--f1", default=F1_FEATURES)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, help="cap frames per RSCD class")
    ap.add_argument("--cache", default="data/features/rscd_probe_feats.npz")
    args = ap.parse_args()

    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rscd = load_rscd(args.rscd, args.limit)
    print(f"  RSCD sample: {len(rscd)} images {rscd.moisture.value_counts().to_dict()}")

    cache = Path(args.cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        Xr, order = z["X"], list(z["paths"])
        if order != list(rscd.path):
            raise SystemExit(f"{cache} does not match the current sample; delete it")
        print(f"  reusing cached RSCD embeddings {Xr.shape}")
    else:
        import torch
        from cache_features import embed
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        Xr = embed(rscd, args.model, 32, device=dev)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=Xr, paths=np.array(rscd.path, dtype=object))

    yr = rscd.moisture.to_numpy()

    # ---- 1. does the probe work at all, in its own domain? ------------------
    probe = make_pipeline(StandardScaler(),
                          LogisticRegression(max_iter=3000, C=1.0,
                                             class_weight="balanced"))
    oof = cross_val_predict(probe, Xr, yr, cv=5)
    print(f"\n  1. probe on RSCD itself (5-fold): accuracy {(oof == yr).mean() * 100:.1f}% "
          f"(chance {max((yr == c).mean() for c in set(yr)) * 100:.1f}%)")
    for c in ["dry", "wet", "water"]:
        m = yr == c
        print(f"       {c:<6} recall {(oof[m] == c).mean() * 100:>5.1f}%   n={m.sum()}")

    # ---- 2. apply it, unchanged, to the F1 frames ---------------------------
    probe.fit(Xr, yr)
    Xf = np.load(Path(args.f1) / "features.npy")
    idx = pd.read_csv(Path(args.f1) / "index.csv")
    if Xf.shape[1] != Xr.shape[1]:
        raise SystemExit(f"feature dims differ ({Xf.shape[1]} vs {Xr.shape[1]}) -- "
                         f"F1 features must come from {args.model}")
    W = idx["W_smooth"].to_numpy(dtype=float)

    proba = probe.predict_proba(Xf)
    classes = list(probe.classes_)
    score = sum(proba[:, classes.index(c)] * WETNESS[c] for c in classes)
    pred = probe.predict(Xf)

    print(f"\n  2. that probe applied to {len(Xf)} F1 frames (never seen in training)")
    print(f"       it labels them: {pd.Series(pred).value_counts().to_dict()}")

    rho = spearmanr(score, W).statistic
    print(f"\n       Spearman(RSCD wetness score, tyre-derived W) = {rho:.3f}")
    print(f"       {'true W bin':<14}{'n':>6}{'mean RSCD score':>18}")
    b = pd.cut(W, [-.01, .05, .3, .6, .8, 1.01],
               labels=["0-.05", ".05-.3", ".3-.6", ".6-.8", ".8-1"])
    for k, g in pd.DataFrame({"b": b, "s": score}).groupby("b", observed=True):
        print(f"       {str(k):<14}{len(g):>6}{g.s.mean():>18.3f}")

    print("\n  3. separation on F1, versus an in-domain probe trained on F1 itself")
    print(f"       {'target':<20}{'RSCD probe AUC':>16}{'in-domain (ref)':>18}")
    for name, yb, ref in [("W > 0.5", W > 0.5, 0.818), ("W > 0.8", W > 0.8, 0.629)]:
        auc = roc_auc_score(yb.astype(int), score)
        print(f"       {name:<20}{auc:>16.3f}{ref:>18.3f}")

    # ---- 3. where do the two supervisions disagree? -------------------------
    out = idx[["race", "file", "state", "W_smooth"]].copy()
    out["rscd_score"] = score
    out["rscd_pred"] = pred
    dest = Path(args.f1) / "rscd_probe.csv"
    out.to_csv(dest, index=False)

    print("\n  4. biggest disagreements by race (RSCD says wetter than the tyres did)")
    out["gap"] = out.rscd_score - out.W_smooth
    g = out.groupby("race").agg(n=("gap", "size"), gap=("gap", "mean"),
                                W=("W_smooth", "mean"), rscd=("rscd_score", "mean"))
    g = g[g.n >= 50].sort_values("gap", ascending=False)
    print(f"       {'race':<24}{'n':>5}{'mean W':>9}{'mean RSCD':>11}{'gap':>8}")
    for r, row in pd.concat([g.head(5), g.tail(3)]).iterrows():
        print(f"       {r:<24}{row.n:>5.0f}{row.W:>9.3f}{row.rscd:>11.3f}{row.gap:>+8.3f}")
    print(f"\n  wrote {dest}")


if __name__ == "__main__":
    sys.exit(main())
