#!/usr/bin/env python3
"""
predict.py  --  Run the trained model on a video: frames -> W -> track state.

This is the whole pipeline of §1 end to end. The head predicts W per frame; the
state machine in model/temporal.py turns the W series into
dry/damp/wet/drying/wetting. Nothing here decides a state directly -- "drying"
is a direction, and only the slope of W over time can see it.

Preprocessing MUST match training exactly or the features land somewhere the
head has never seen: crop the left 18% (timing tower), resize to a 256px short
side, then the backbone's own processor. Those three numbers are recorded in the
model bundle rather than hardcoded here, so a retrained model carrying different
values still runs correctly.

A caveat worth carrying: on an EDITED highlight the timeline is fiction. Minute
3 might be lap 8 and minute 4 lap 40, so the slope -- and therefore every
drying/wetting call -- is meaningless. Use --raw for those and read only W. The
state output is trustworthy on continuous footage.

Usage
-----
    python scripts/predict.py --video data/raw/2021_Belgian_GP.mp4
    python scripts/predict.py --video race.mp4 --interval 2.0 --out preds.csv
    python scripts/predict.py --frames data/frames/2019_German_R
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_MODEL = "model/w_head.joblib"


def frames_from_video(path, interval_s, crop_left, short_side):
    """Decode at a fixed interval, applying the training-time preprocessing."""
    import av

    container = av.open(str(path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    tb = float(stream.time_base)

    imgs, times, next_t = [], [], 0.0
    for frame in container.decode(stream):
        if frame.pts is None:
            continue
        t = float(frame.pts * tb)
        if t + 1e-6 < next_t:
            continue
        img = frame.to_image()
        if crop_left > 0:
            w, h = img.size
            img = img.crop((int(round(w * crop_left)), 0, w, h))
        w, h = img.size
        scale = short_side / min(w, h)
        if scale < 1.0:
            img = img.resize((round(w * scale), round(h * scale)))
        imgs.append(img)
        times.append(t)
        next_t = t + interval_s
    container.close()
    return imgs, np.array(times, dtype=float)


def embed_images(imgs, backbone, device, batch_size=32,
                 proc=None, model=None, progress=None):
    """
    Images -> (n, dim) float32 features.

    `proc`/`model` may be passed in already loaded. The CLI leaves them None and
    pays the load cost once per run, which is fine; a long-lived server MUST pass
    them, or every request re-reads ~330 MB of weights off disk.

    `progress` is called as progress(done, total) after each batch, so a caller
    driving a UI can report something during the slow part.
    """
    import torch

    if proc is None or model is None:
        from transformers import AutoImageProcessor, AutoModel
        proc = AutoImageProcessor.from_pretrained(backbone)
        model = AutoModel.from_pretrained(backbone).to(device).eval()

    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch_size):
            batch = proc(images=imgs[s:s + batch_size], return_tensors="pt").to(device)
            h = model(**batch).last_hidden_state
            # Must match cache_features.embed: CLS then mean of patch tokens.
            out.append(torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=-1).cpu().numpy())
            if progress is not None:
                progress(min(s + batch_size, len(imgs)), len(imgs))
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--video")
    ap.add_argument("--frames", help="a data/frames/<race> dir instead of a video")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    ap.add_argument("--out")
    ap.add_argument("--raw", action="store_true",
                    help="skip the state machine and report W only -- correct for "
                         "edited highlights, where the timeline is not real time")
    args = ap.parse_args()

    import joblib
    import torch

    from model.temporal import derive_temporal

    bundle = joblib.load(args.model)
    print(f"  model: {args.model}")
    print(f"    backbone {bundle['backbone']}, crop {bundle['crop_left_frac']}, "
          f"short side {bundle['short_side']}")
    print(f"    trained on {bundle['n_train']} frames / {bundle['n_races']} races")
    # bundle['cv_mae'] was measured on the shot-filtered subset this head trained
    # on -- frames with clearly visible track, i.e. an easier problem than the
    # arbitrary footage this script is handed. Report both, and label which is
    # which, rather than quoting the flattering one as "the" accuracy.
    if bundle.get("shot_filtered"):
        print(f"    cv MAE {bundle['cv_mae']:.4f} on the shot-FILTERED subset "
              f"(optimistic); 0.1677 unfiltered over 5657 frames")
    else:
        print(f"    cv MAE {bundle['cv_mae']:.4f}")

    if args.frames:
        man = pd.read_csv(Path(args.frames) / "manifest.csv")
        from PIL import Image
        # Already preprocessed at extraction time -- do not crop twice.
        imgs = [Image.open(Path(args.frames) / f).convert("RGB") for f in man["file"]]
        times = man["video_time_s"].to_numpy(dtype=float)
        truth = man["W_smooth"].to_numpy(dtype=float)
    elif args.video:
        imgs, times = frames_from_video(args.video, args.interval,
                                        bundle["crop_left_frac"], bundle["short_side"])
        truth = None
    else:
        raise SystemExit("pass --video or --frames")

    print(f"\n  {len(imgs)} frames over {times.max() - times.min():.0f}s of video")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = embed_images(imgs, bundle["backbone"], dev)
    if X.shape[1] != bundle["feature_dim"]:
        raise SystemExit(f"feature dim {X.shape[1]} != {bundle['feature_dim']} in bundle")

    W = np.clip(bundle["model"].predict(X), 0.0, 1.0)
    out = pd.DataFrame({"video_time_s": times, "W_pred": W})

    if not args.raw:
        # derive_temporal owns the ordering (smooth, then slope, then band).
        # Both this path and build_labels.py call it, so they cannot drift.
        # Returns a dict of columns, not a DataFrame -- same as build_labels.py.
        t = derive_temporal(pd.Series(W), pd.Series(times), args.interval)
        for col, values in t.items():
            out[col] = values

    print(f"\n  W: mean {W.mean():.3f}  min {W.min():.3f}  max {W.max():.3f}")
    if not args.raw and "state" in out:
        print(f"  states: {out['state'].value_counts().to_dict()}")
    if truth is not None:
        print(f"  vs manifest truth: MAE {np.abs(W - truth).mean():.4f}  "
              f"(true W mean {truth.mean():.3f})")
        print("  NOTE: only honest if this race was NOT in training -- it almost "
              "certainly was. See the CV number above for the real figure.")

    dest = args.out or "predictions.csv"
    out.to_csv(dest, index=False)
    print(f"\n  wrote {dest}")


if __name__ == "__main__":
    sys.exit(main())
