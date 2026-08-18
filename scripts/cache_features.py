#!/usr/bin/env python3
"""
cache_features.py  --  Step 3a. Embed every frame once, with the backbone frozen.

Why this exists instead of a fine-tune
--------------------------------------
Originally written for a Snapdragon X running x64 Python under emulation -- no
CUDA, 8 emulated threads -- where fine-tuning a ViT over ~10k frames was an
overnight job and you do not get to iterate on an overnight job.

⚠️ That constraint no longer holds. Measured 2026-08-09 on the current machine
(RTX 3050 6GB, torch cu126): **64 img/s, so the whole 5,657-frame corpus
re-embeds in ~1.5 minutes.** Caching is still the right default -- head
experiments take seconds instead of minutes, and the cache is what makes the
out-of-fold apparatus cheap -- but "re-embedding is expensive" is no longer a
reason to avoid changing the feature definition (pooling, crop, resolution).
Those are now cheap experiments. Fine-tuning the backbone is also feasible on
compute now; the argument against it is statistical, not computational -- 41
independent race groups and 4 wet circuits.

So: run the backbone forward exactly ONCE, write the embeddings to disk, and
train the head on those. The expensive pass happens a single time; after that
every experiment on the head takes seconds, because it is a small regression on
a few hundred dimensions instead of a vision model.

What you give up is the backbone adapting to F1 footage. What you get is the
ability to try ten ideas before lunch. On a seven-day build that trade is not
close -- and if the frozen head plateaus, the cached frames are only ~360 MB
and upload to a free Kaggle GPU in minutes.

DINOv2 is the default rather than a supervised ImageNet ViT because surface
wetness is a texture/reflectance property, and DINOv2's features are noticeably
stronger on that kind of low-level signal than class-supervised ones.

Usage
-----
    python scripts/cache_features.py                       # every manifest found
    python scripts/cache_features.py --model facebook/dinov2-base
    python scripts/cache_features.py --limit 200           # quick smoke test
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
# -base, matching train_head.py's DEFAULT_FEATURES. These two defaults MUST
# agree: when they did not, a bare `cache_features.py` wrote a -small cache
# that a bare `train_head.py` then did not read, and the numbers each printed
# were comparable to nothing. See CONTEXT.md section 5.
DEFAULT_MODEL = "facebook/dinov2-base"


def audited_out_frames():
    """
    (race, file) pairs a manual audit rejected -- frames whose W label is a claim
    their pixels cannot support (no road surface anywhere in shot).

    Same source of truth as train_head.audited_out_frames: data/labels/audit_*.csv.
    Read rather than hardcoded, so a future audit is picked up automatically.
    """
    out = set()
    for f in sorted((REPO_ROOT / "data" / "labels").glob("audit_*.csv")):
        d = pd.read_csv(f)
        if "verdict" not in d.columns:
            continue
        race = f.stem[len("audit_"):]
        out |= {(race, x) for x in d.loc[d["verdict"] == "drop", "file"]}
    return out


def load_manifests(frames_dir, limit=None, keep_audited=False):
    """
    Every manifest.csv under data/frames, stacked, with resolved paths.

    Audit-rejected frames are dropped here. The manifests deliberately still list
    them -- a manifest records what was EXTRACTED, and the audit is a judgement
    layered on top -- so the filter has to happen at load time. Without it, a
    rebuild silently reintroduces every rejected frame and train_head.py then
    refuses to run on the cache it was just told to rebuild.
    """
    rows = []
    for man in sorted(Path(frames_dir).glob("*/manifest.csv")):
        df = pd.read_csv(man)
        # `m=man` binds this iteration's manifest into the lambda. .map() runs
        # eagerly so late binding would not actually bite here, but a closure
        # over a loop variable is one refactor away from silently pointing every
        # row at the last race's directory.
        df["path"] = df["file"].map(lambda f, m=man: str(m.parent / f))
        df["race"] = df.get("race", man.parent.name)
        rows.append(df)
    if not rows:
        raise SystemExit(f"no manifests under {frames_dir} -- run extract_frames.py first")
    out = pd.concat(rows, ignore_index=True)
    out = out[out["W_smooth"].notna()].reset_index(drop=True)

    if not keep_audited:
        bad = audited_out_frames()
        if bad:
            keep = ~pd.Series(
                [(r, f) in bad for r, f in zip(out["race"], out["file"])],
                index=out.index)
            n = int((~keep).sum())
            if n:
                print(f"  dropping {n} audit-rejected frames (data/labels/audit_*.csv)")
                out = out[keep].reset_index(drop=True)

    if limit:
        out = out.head(limit)
    return out


def embed(index, model_name, batch_size, device="cpu"):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    print(f"  loading {model_name} ...")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    feats = []
    t0 = time.time()
    n = len(index)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            chunk = index.iloc[start:start + batch_size]
            imgs = [Image.open(p).convert("RGB") for p in chunk["path"]]
            inputs = processor(images=imgs, return_tensors="pt").to(device)
            out = model(**inputs)

            # CLS token plus mean-pooled patches. The CLS carries the global
            # read, the patch mean carries surface texture that pooling to a
            # single token tends to wash out -- wetness lives in the texture.
            hidden = out.last_hidden_state
            vec = torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=-1)
            feats.append(vec.cpu().numpy().astype(np.float32))

            done = min(start + batch_size, n)
            if done % (batch_size * 10) == 0 or done == n:
                rate = done / (time.time() - t0)
                eta = (n - done) / max(rate, 1e-6)
                print(f"    {done}/{n}  {rate:.1f} img/s  eta {eta / 60:.1f} min")

    return np.concatenate(feats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="only embed the first N frames")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--gpu", choices=["auto", "on", "off"], default="auto",
                    help="run the backbone on CUDA (default: auto-detect)")
    ap.add_argument("--keep-audited", action="store_true",
                    help="do NOT drop audit-rejected frames. Only for rebuilding "
                         "a historical cache deliberately -- train_head.py will "
                         "refuse to train on the result")
    args = ap.parse_args()

    # embed() has always taken a device; main() used to never pass one, so the
    # whole pass ran on CPU no matter what hardware was underneath it.
    if args.gpu == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    else:
        device = "cuda" if args.gpu == "on" else "cpu"

    index = load_manifests(args.frames, args.limit, keep_audited=args.keep_audited)
    print(f"  {len(index)} frames across {index['race'].nunique()} races")
    print(f"  {index['state'].value_counts().to_dict()}")
    print(f"  device: {device}")

    feats = embed(index, args.model, args.batch_size, device=device)

    out_dir = Path(args.out) / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "features.npy", feats)
    index.to_csv(out_dir / "index.csv", index=False)

    print(f"\n  features {feats.shape} -> {out_dir / 'features.npy'}")
    print(f"  index    {len(index)} rows -> {out_dir / 'index.csv'}")
    print(f"  on disk  {feats.nbytes / 1024 / 1024:.1f} MB")
    print("\n  NEXT: python scripts/train_head.py")


if __name__ == "__main__":
    sys.exit(main())
