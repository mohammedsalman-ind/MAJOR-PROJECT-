#!/usr/bin/env python3
"""
shot_filter.py  --  Drop the frames that have no track surface in them.

Why
---
Broadcast cuts to crowds, garages, podiums and full-screen graphics. Those
frames inherit whatever the track was doing and are pure noise -- CONTEXT.md
§7.1, measured at roughly 30% by inspection. The damage is worst exactly where
the data is thinnest: `wet` is 195 frames, so ~60 junk ones is a third of the
class.

It also gates the RSCD question. That probe reads road texture and nothing
else, so a frame showing a grandstand handicaps it in a way it does not
handicap an F1-trained probe (which can lean on spray, gloom, wet-weather
liveries). Re-running the probe on filtered frames is the clean test of whether
the domain gap is real or just framing.

How
---
Zero-shot CLIP against two sets of prompts, one describing track-visible shots
and one describing everything else. No hand-labelling, which is the only reason
this is a one-hour job rather than a one-day job.

Decisions are made per SHOT, not per frame. A shot is ~30 consecutive frames
(see train_head.assign_shots), so averaging over it is far steadier than
trusting any single frame, and a shot is genuinely one scene -- if the camera is
on the crowd, it is on the crowd for all of it.

Note the criterion is "is track surface visible", NOT "is this an external
camera". Onboard shots look down the track and are perfectly good training data;
a close-up of a driver's face is not.

Usage
-----
    python scripts/shot_filter.py                  # score and report, writes CSV
    python scripts/shot_filter.py --threshold 0.5
    python scripts/shot_filter.py --samples 6      # dump frames either side of
                                                   # the cut, to eyeball it
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_FEATURES = "data/features/facebook__dinov2-base"
CLIP_MODEL = "openai/clip-vit-base-patch32"

TRACK_PROMPTS = [
    "a formula 1 car driving on a race track, tarmac visible",
    "racing cars on a circuit seen from a trackside camera",
    "an onboard camera view looking ahead down a race track",
    "an aerial view of a race circuit with cars on the asphalt",
]

OTHER_PROMPTS = [
    "a crowd of spectators in a grandstand",
    "mechanics working in a pit garage",
    "a close-up of a person's face or helmet",
    "a television graphic showing text, timing or race results",
    "a trophy ceremony on a podium with people celebrating",
    "an interview with a person talking to camera",
]


def _vec(out):
    """
    Pull the embedding tensor out of get_*_features().

    transformers 5.x returns a BaseModelOutputWithPooling here where older
    versions returned a bare tensor; `pooler_output` is the projected
    joint-space vector. Handle both so this does not break on a version bump.
    """
    if hasattr(out, "pooler_output"):
        return out.pooler_output
    if hasattr(out, "last_hidden_state"):
        raise SystemExit("CLIP returned no pooler_output -- unexpected model variant")
    return out


def clip_track_score(paths, model_name, batch_size=64, device="cpu"):
    """P(track) per frame: softmax over all prompts, summed over track prompts."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    print(f"  loading {model_name} on {device} ...")
    proc = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()

    prompts = TRACK_PROMPTS + OTHER_PROMPTS
    n_track = len(TRACK_PROMPTS)
    with torch.no_grad():
        tfeat = _vec(model.get_text_features(
            **proc(text=prompts, return_tensors="pt", padding=True).to(device)))
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)

    out = []
    with torch.no_grad():
        for s in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[s:s + batch_size]]
            ifeat = _vec(model.get_image_features(
                **proc(images=imgs, return_tensors="pt").to(device)))
            ifeat = ifeat / ifeat.norm(dim=-1, keepdim=True)
            logits = model.logit_scale.exp() * ifeat @ tfeat.T
            p = logits.softmax(dim=-1).cpu().numpy()
            out.append(p[:, :n_track].sum(axis=1))
            if (s // batch_size) % 20 == 0:
                print(f"    {min(s + batch_size, len(paths))}/{len(paths)}", flush=True)
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--model", default=CLIP_MODEL)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="keep shots whose mean P(track) is at least this")
    ap.add_argument("--samples", type=int, default=0,
                    help="copy N example frames from each side of the cut into "
                         "data/frames/_filter_check/ so a human can check it")
    ap.add_argument("--cache", default="data/features/shot_filter_scores.csv")
    args = ap.parse_args()

    from train_head import assign_shots

    X = np.load(Path(args.features) / "features.npy")
    idx = pd.read_csv(Path(args.features) / "index.csv")
    idx["shot"] = assign_shots(idx, X)
    print(f"  {len(idx)} frames, {idx.shot.nunique()} shots, {idx.race.nunique()} races")

    cache = Path(args.cache)
    if cache.exists():
        prev = pd.read_csv(cache)
        if len(prev) == len(idx) and (prev.path.tolist() == idx.path.tolist()):
            idx["p_track"] = prev.p_track.to_numpy()
            print(f"  reusing cached CLIP scores from {cache}")
        else:
            cache.unlink()
    if "p_track" not in idx:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        idx["p_track"] = clip_track_score(idx.path.tolist(), args.model, device=dev)
        idx[["path", "p_track"]].to_csv(cache, index=False)

    shot = idx.groupby("shot")["p_track"].mean()
    idx["shot_p"] = idx.shot.map(shot)
    idx["keep"] = idx.shot_p >= args.threshold

    print("\n  per-frame P(track) percentiles: "
          + "  ".join(f"p{q}={np.percentile(idx.p_track, q):.2f}" for q in (5, 25, 50, 75, 95)))
    print(f"\n  at threshold {args.threshold}: keeping {idx.keep.sum()}/{len(idx)} frames "
          f"({idx.keep.mean() * 100:.1f}%), "
          f"{shot.ge(args.threshold).sum()}/{len(shot)} shots")

    print(f"\n  {'state':<9}{'frames':>8}{'kept':>8}{'dropped':>9}{'% kept':>9}")
    for st in ["dry", "damp", "wetting", "drying", "wet"]:
        m = idx.state == st
        if not m.any():
            continue
        k = idx.loc[m, "keep"].sum()
        print(f"  {st:<9}{m.sum():>8}{k:>8}{m.sum() - k:>9}{k / m.sum() * 100:>8.1f}%")

    worst = idx.groupby("race")["keep"].agg(["size", "mean"]).sort_values("mean")
    print("\n  races losing the most (bottom 6):")
    for r, row in worst.head(6).iterrows():
        print(f"    {r:<24}{row['size']:>5.0f} frames  {row['mean'] * 100:>5.1f}% kept")

    dest = Path(args.features) / "shot_filter.csv"
    idx[["race", "file", "path", "state", "W_smooth", "shot", "p_track", "shot_p", "keep"]] \
        .to_csv(dest, index=False)
    print(f"\n  wrote {dest}")

    if args.samples:
        import shutil
        out = REPO_ROOT / "data" / "frames" / "_filter_check"
        shutil.rmtree(out, ignore_errors=True)
        (out / "kept").mkdir(parents=True)
        (out / "dropped").mkdir(parents=True)
        rng = np.random.default_rng(0)
        for side, sub in [(True, "kept"), (False, "dropped")]:
            pool = idx[idx.keep == side]
            pick = pool.iloc[rng.choice(len(pool), min(args.samples, len(pool)), replace=False)]
            for _, r in pick.iterrows():
                shutil.copy(r.path, out / sub / f"{r.shot_p:.2f}_{r.race}_{r.file}")
        print(f"  sample frames -> {out}")


if __name__ == "__main__":
    sys.exit(main())
