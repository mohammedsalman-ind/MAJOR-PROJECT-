#!/usr/bin/env python3
"""
prune_audited.py  --  Remove audit-rejected frames from an existing feature cache.

Why this rather than re-embedding
---------------------------------
`train_head.py` refuses to run against a cache built before an audit, and tells
you to re-embed. That advice does not actually work on its own: `cache_features`
reads `data/frames/*/manifest.csv`, the rejected frames are still listed there,
and a rebuild would faithfully reintroduce every one of them. (That is fixed now
-- cache_features skips audited frames -- but a cache built before that fix still
needs cleaning, and this is how.)

Re-embedding is also the wrong tool. DINOv2 embeds each frame independently:
there is no cross-frame dependency, no batch statistic, nothing that makes a
kept frame's vector depend on whether a rejected one was in the run. So the
surviving rows are already correct, and the cache is STALE rather than WRONG.
Dropping rows keeps those vectors bit-identical to the ones the published model
was trained on. Recomputing them -- especially on a different machine, with a
different torch build or a CUDA-vs-CPU float path -- would replace known-good
numbers with subtly different ones for no gain.

Note on shot_filter.csv
-----------------------
Its per-frame `p_track` scores are dropped, NOT recomputed. The `keep` flag is a
per-SHOT mean, and the rejected frames are crowd/garage/graphics, i.e. low
p_track by construction. Removing them and re-averaging would raise a junk
shot's score and could flip it from drop to keep -- using the audit to make
non-track shots look more track-visible, which is the same evidence counted
twice. The filter's job is to judge the shot as broadcast.

Usage
-----
    python scripts/prune_audited.py --dry-run
    python scripts/prune_audited.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

FEATURES_ROOT = REPO_ROOT / "data" / "features"


def audited_out_frames():
    """(race, file) pairs a manual audit rejected. Same source as train_head."""
    out = set()
    for f in sorted((REPO_ROOT / "data" / "labels").glob("audit_*.csv")):
        d = pd.read_csv(f)
        if "verdict" not in d.columns:
            continue
        race = f.stem[len("audit_"):]
        out |= {(race, x) for x in d.loc[d["verdict"] == "drop", "file"]}
    return out


def mask_for(df, bad):
    """True where the row should be KEPT."""
    if {"race", "file"} <= set(df.columns):
        return ~pd.Series(
            [(r, f) in bad for r, f in zip(df["race"], df["file"])], index=df.index
        )
    if "path" in df.columns:
        # shot_filter_scores.csv is keyed by path only, and written with Windows
        # separators ("data\frames\<race>\<file>.jpg"). Normalise, then match on
        # the last two components rather than the whole string, so the same file
        # matches regardless of where the repo lives.
        bad_pairs = {f"{r}/{f}" for r, f in bad}
        tail = (df["path"].astype(str)
                .str.replace("\\", "/", regex=False)
                .str.rsplit("/", n=2).str[-2:].str.join("/"))
        return ~tail.isin(bad_pairs)
    return None


def prune_dir(d: Path, bad, dry):
    """Prune one backbone cache directory, keeping index.csv and features.npy aligned."""
    changed = []
    index_path, feat_path = d / "index.csv", d / "features.npy"

    keep_mask = None
    if index_path.exists():
        idx = pd.read_csv(index_path)
        keep_mask = mask_for(idx, bad)
        n_drop = int((~keep_mask).sum())
        if n_drop:
            changed.append(f"index.csv          {len(idx)} -> {len(idx) - n_drop}")
            if not dry:
                idx[keep_mask].to_csv(index_path, index=False)

        # features.npy is row-aligned to the ORIGINAL index, so it must be
        # sliced with the same mask, in the same order, before index is rewritten.
        if feat_path.exists() and n_drop:
            X = np.load(feat_path)
            if len(X) != len(idx):
                raise SystemExit(
                    f"{feat_path}: {len(X)} rows but index has {len(idx)} -- "
                    f"cache is inconsistent, refusing to touch it")
            changed.append(f"features.npy       {X.shape} -> ({len(X) - n_drop}, {X.shape[1]})")
            if not dry:
                np.save(feat_path, X[keep_mask.to_numpy()])

    for csv in sorted(d.glob("*.csv")):
        if csv.name == "index.csv":
            continue
        df = pd.read_csv(csv)
        m = mask_for(df, bad)
        if m is None:
            continue
        n_drop = int((~m).sum())
        if n_drop:
            changed.append(f"{csv.name:18s} {len(df)} -> {len(df) - n_drop}")
            if not dry:
                df[m].to_csv(csv, index=False)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(FEATURES_ROOT))
    args = ap.parse_args()

    bad = audited_out_frames()
    if not bad:
        print("  no audit_*.csv with a `drop` verdict -- nothing to do")
        return 0
    print(f"  {len(bad)} audit-rejected frames from "
          f"{len({r for r, _ in bad})} race(s)\n")

    root = Path(args.root)
    total = 0
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        changed = prune_dir(d, bad, args.dry_run)
        if changed:
            print(f"  {d.name}/")
            for c in changed:
                print(f"      {c}")
            total += len(changed)

    # loose CSVs at the features root (shot_filter_scores.csv)
    for csv in sorted(root.glob("*.csv")):
        df = pd.read_csv(csv)
        m = mask_for(df, bad)
        if m is None or (~m).sum() == 0:
            continue
        print(f"  {csv.name}  {len(df)} -> {int(m.sum())}")
        if not args.dry_run:
            df[m].to_csv(csv, index=False)
        total += 1

    if not total:
        print("  cache is already clean")
    elif args.dry_run:
        print("\n  --dry-run: nothing written.")
    else:
        print("\n  done. Re-run train_head.py to regenerate the OOF tables.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
