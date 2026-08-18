#!/usr/bin/env python3
"""
extract_frames.py  --  Step 2 of Weather Whiplash.

Turns (race video + labels CSV) into a folder of JPEGs plus a manifest that
says, for every frame, what the track was doing when it was shot.

There are exactly two ways to silently ruin this dataset, and both of them
produce a training set that looks completely fine until the model refuses to
learn. This script exists to make both of them explicit:

1. ALIGNMENT.  Session time (what the labels use) is not video time (what the
   file uses). Every session has dead air before green -- 2022 Monaco has 124
   minutes of it before a single car turns a lap. Get the offset wrong and you
   will confidently label a formation lap as a drying race, and nothing
   downstream will complain. Find it with --probe, apply it with --offset.

2. CLASS BALANCE.  Pooled over four wet races, 'dry' outweighs 'wetting' by
   about 9:1 in wall-clock minutes. But the label interval (5s) is not the
   video frame rate (25fps), so nothing forces you to sample every state at
   the same rate. RATE_FPS below turns that imbalance into a knob you set,
   rather than a property of the weather you inherit.

Usage
-----
    # what WOULD be extracted -- reads the CSV only, no video required
    python scripts/extract_frames.py --labels labels_2022_Monaco_R.csv --dry-run

    # dump frames across the video so you can eyeball where green actually is
    python scripts/extract_frames.py --labels ... --video ... --probe

    # the real thing
    python scripts/extract_frames.py --labels ... --video ... --offset 7446

Output
------
    data/frames/<tag>/*.jpg          one frame per planned sample
    data/frames/<tag>/manifest.csv   path -> W, state, band, both clocks
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.temporal import SAMPLE_INTERVAL_S  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------
# CONFIG
# --------------------------------------------------------------------------

# Frames per second to pull, PER STATE. These are deliberately lopsided.
#
# Wall-clock minutes pooled over Monaco 22 / Zandvoort 23 / Istanbul 21 /
# Suzuka 22:  dry 150, damp 189, wet 28, drying 30, wetting 17. Multiplying
# through by these rates lands every class within spitting distance of 2000
# frames, which is the point. Raise a number here rather than going and
# finding another race.
RATE_FPS = {
    "dry":     0.20,
    "damp":    0.20,
    "wet":     1.00,
    "drying":  1.50,
    "wetting": 2.00,
    "unknown": 0.00,   # no cars running -- there is nothing to look at
}

JPEG_QUALITY = 90
SHORT_SIDE = 256       # store a bit above ViT's 224 so the train-time crop has room

# Fraction of the frame WIDTH chopped off the left before saving.
#
# The broadcast timing tower lives there -- about 17% of the frame, in every
# shot, in both the 2019 and 2022 graphic layouts. Two reasons it has to go:
#
# 1. LEAKAGE. The 2022+ tower carries a tyre-compound column. On 2022 Monaco
#    lap 12 it reads 'W' for the leading rows -- and W_field is computed from
#    exactly those compounds. A model that learns to read that column has
#    learned to read its own labels off the picture, and it will look brilliant
#    right up until it meets a frame without a tower.
# 2. OCCLUSION. Even where it cannot leak, it is a sixth of every image spent
#    on a graphic instead of on asphalt.
#
# 0.18 clears the tower with a little margin and still leaves 373x256 from a
# 16:9 source, comfortably above the 224 the ViT crops to.
CROP_LEFT_FRAC = 0.18

# --------------------------------------------------------------------------
# PLANNING  (pure -- runs without a video file, which is what --dry-run uses)
# --------------------------------------------------------------------------


def load_labels(path):
    df = pd.read_csv(path)
    missing = {"session_time_s", "state"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path} is missing columns: {sorted(missing)}")
    return df.sort_values("session_time_s").reset_index(drop=True)


def build_blocks(df, interval_s=SAMPLE_INTERVAL_S):
    """
    Collapse consecutive same-state rows into (state, t_start, t_end) blocks.

    Sampling per block rather than per row means the output frames are evenly
    spaced in time inside a state, instead of clumping at label boundaries.
    """
    state = df["state"].fillna("unknown").to_numpy()
    t = df["session_time_s"].to_numpy(dtype=float)

    blocks = []
    i = 0
    while i < len(state):
        j = i
        while j + 1 < len(state) and state[j + 1] == state[i]:
            j += 1
        blocks.append((str(state[i]), float(t[i]), float(t[j]) + interval_s))
        i = j + 1
    return blocks


def plan_samples(blocks, rates=None):
    """Expand blocks into the exact session times we want a frame at."""
    rates = rates or RATE_FPS
    rows = []
    for state, t0, t1 in blocks:
        fps = rates.get(state, 0.0)
        if fps <= 0:
            continue
        step = 1.0 / fps
        n = int(np.floor((t1 - t0) / step))
        if n <= 0:
            continue
        for k in range(n):
            rows.append({"session_time_s": t0 + k * step, "plan_state": state})
    if not rows:
        raise SystemExit("Nothing to extract -- every state has rate 0.")
    return pd.DataFrame(rows).sort_values("session_time_s").reset_index(drop=True)


def attach_labels(plan, labels):
    """Pull W / band / slope onto each planned frame by nearest label row."""
    cols = [c for c in ["W_smooth", "slope", "band", "state", "n_running"]
            if c in labels.columns]
    out = pd.merge_asof(
        plan,
        labels[["session_time_s"] + cols].sort_values("session_time_s"),
        on="session_time_s",
        direction="nearest",
        tolerance=SAMPLE_INTERVAL_S,
    )
    return out.dropna(subset=["state"]).reset_index(drop=True)


def summarise(plan, tag, offset=None, duration=None):
    print(f"\n  extraction plan for {tag}")
    print(f"  {'state':<10} {'frames':>7} {'minutes':>9} {'fps':>6}")
    print("  " + "-" * 35)
    for state, n in plan["plan_state"].value_counts().items():
        fps = RATE_FPS.get(state, 0.0)
        print(f"  {state:<10} {n:>7} {n / fps / 60:>9.1f} {fps:>6.2f}")
    print("  " + "-" * 35)
    total = len(plan)
    print(f"  {'TOTAL':<10} {total:>7} {'':>9} ")
    print(f"\n  approx disk: {total * 35 / 1024:.0f} MB at {SHORT_SIDE}px short side, q{JPEG_QUALITY}")

    if offset is not None:
        vt0 = plan["session_time_s"].min() - offset
        vt1 = plan["session_time_s"].max() - offset
        print(f"  video span needed: {vt0 / 60:.1f} -> {vt1 / 60:.1f} min (offset {offset:.1f}s)")
        if duration is not None:
            if vt0 < 0 or vt1 > duration:
                print(f"  !! video is {duration / 60:.1f} min -- the plan falls outside it.")
                print("     The offset is almost certainly wrong. Run --probe.")


# --------------------------------------------------------------------------
# VIDEO
# --------------------------------------------------------------------------


def open_video(path):
    try:
        import av
    except ImportError as exc:
        raise SystemExit("PyAV not installed.  pip install av") from exc

    container = av.open(str(path))
    if not container.streams.video:
        raise SystemExit(f"No video stream in {path}")
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    duration = float(container.duration / 1_000_000) if container.duration else None
    return container, stream, duration


def _to_jpeg(frame, out_path, short_side=SHORT_SIDE, quality=JPEG_QUALITY,
             crop_left=None):
    # Resolved at call time, not bound as a default: a default argument freezes
    # CROP_LEFT_FRAC at import, so anything that sets the module constant
    # afterwards is ignored while still reading back its new value. That
    # disagreement is invisible -- the frames come out cropped either way.
    crop_left = CROP_LEFT_FRAC if crop_left is None else crop_left
    img = frame.to_image()
    # Crop BEFORE the resize, so short_side describes the stored image and not
    # some intermediate that no longer exists on disk.
    if crop_left > 0:
        w, h = img.size
        img = img.crop((int(round(w * crop_left)), 0, w, h))
    w, h = img.size
    scale = short_side / min(w, h)
    if scale < 1.0:
        img = img.resize((round(w * scale), round(h * scale)))
    img.save(out_path, "JPEG", quality=quality)


def extract(video_path, plan, offset, out_dir, limit=None, crop_left=None):
    """
    Walk the video once, in order, grabbing the planned frames as we pass them.

    Seeking per frame would be correct and unbearably slow -- a couple of
    thousand seeks into a two-hour file. Instead we decode forward and only
    seek when the next target is far enough ahead to be worth it.
    """
    container, stream, duration = open_video(video_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = plan.copy()
    # Align mode arrives with video_time_s already resolved per frame by the
    # OCR lap reader; only the continuous-broadcast path needs a linear offset.
    if "video_time_s" not in targets.columns:
        targets["video_time_s"] = targets["session_time_s"] - offset
    targets = targets[targets["video_time_s"] >= 0]
    if duration is not None:
        targets = targets[targets["video_time_s"] <= duration]
    targets = targets.reset_index(drop=True)

    if targets.empty:
        raise SystemExit(
            "Every planned frame falls outside the video. The offset is wrong -- run --probe."
        )
    if limit:
        targets = targets.head(limit)

    import av

    time_base = float(stream.time_base)
    rows = []
    idx = 0
    n_targets = len(targets)
    SEEK_AHEAD_S = 8.0
    last_decoded = -1e9

    # One decode generator, held across targets. Rebuilding it per frame looks
    # harmless and is not: once the stream hits EOF, a fresh container.decode()
    # raises EOFError rather than yielding nothing.
    gen = container.decode(stream)
    exhausted = False

    while idx < n_targets and not exhausted:
        want = float(targets.at[idx, "video_time_s"])

        # Seeking is expensive; only do it when decoding forward would be worse.
        if want - last_decoded > SEEK_AHEAD_S or want < last_decoded:
            container.seek(int(want / time_base), stream=stream, any_frame=False, backward=True)
            gen = container.decode(stream)
            last_decoded = -1e9

        while True:
            try:
                frame = next(gen)
            except (StopIteration, av.error.EOFError):
                exhausted = True
                break
            if frame.pts is None:
                continue
            t = float(frame.pts * time_base)
            last_decoded = t
            if t + 1e-6 < want:
                continue

            row = targets.loc[idx].to_dict()
            # Name by VIDEO time, not session time. In align mode many frames
            # share one lap and therefore one session time, and naming by that
            # would silently overwrite them down to a single file per lap.
            name = f"v{int(round(t * 1000)):09d}.jpg"
            _to_jpeg(frame, out_dir / name, crop_left=crop_left)
            row["file"] = name
            row["video_time_s"] = t
            rows.append(row)

            idx += 1
            if idx % 200 == 0:
                print(f"    {idx}/{n_targets} frames")
            break

    if exhausted and idx < n_targets:
        print(f"  ran out of video at target {idx}/{n_targets} "
              f"({n_targets - idx} planned frames not written)")

    container.close()
    return pd.DataFrame(rows)


def probe(video_path, out_dir, labels, n=24):
    """
    Dump evenly spaced frames with their video timestamps in the filename.

    Find the one where the race actually goes green, then:
        offset = <green session time printed below> - <video time in filename>
    """
    container, stream, duration = open_video(video_path)
    if duration is None:
        raise SystemExit("Cannot read video duration -- probe needs it.")

    out_dir.mkdir(parents=True, exist_ok=True)
    time_base = float(stream.time_base)
    times = np.linspace(0, duration * 0.999, n)

    print(f"  video is {duration / 60:.1f} min; dumping {n} probe frames")
    for want in times:
        container.seek(int(want / time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * time_base)
            # No crop here on purpose: probe frames are for a human hunting the
            # green flag, and the lap counter they navigate by lives in the very
            # strip the training crop throws away.
            _to_jpeg(frame, out_dir / f"probe_{t:08.1f}s.jpg", short_side=360,
                     crop_left=0.0)
            break
    container.close()

    running = labels[labels.get("n_running", pd.Series(dtype=float)).fillna(0) > 0]
    print(f"\n  probe frames -> {out_dir}")
    if len(running):
        green = running["session_time_s"].min()
        print(f"  first running lap is at session time {green:.1f}s ({green / 60:.1f} min)")
        print("  find the frame where the race goes green, then:")
        print(f"      --offset {green:.0f} - <that frame's video seconds>")
    print("  (offset = session time that corresponds to video t=0; it can be negative)")


# --------------------------------------------------------------------------
# SELF TEST  (no race video needed -- builds one with known timestamps)
# --------------------------------------------------------------------------


def _encode_idx(i):
    """Frame index -> RGB, quantised to steps of 8 so h264 rounding can't corrupt it."""
    return ((i % 30) * 8, ((i // 30) % 30) * 8, ((i // 900) % 30) * 8)


def _decode_idx(px):
    r, g, b = (int(round(px[:, :, k].astype(float).mean() / 8)) for k in range(3))
    return r + 30 * g + 900 * b


def selftest():
    """
    Proves the seek/decode walk lands on the right frame.

    The failure this is really guarding against is silent: a seek bug does not
    crash, it hands you the wrong frame with a plausible timestamp, and you
    train on mislabelled images. So the synthetic video encodes each frame's
    own index into its pixels, and we check the picture against the manifest.
    """
    import tempfile

    import av
    from PIL import Image

    print("Self-test: synthetic video with pixel-encoded frame indices\n")

    tmp = Path(tempfile.mkdtemp())
    vid = tmp / "synth.mp4"
    fps, dur, offset = 10, 240, 120.0

    container = av.open(str(vid), "w")
    st = container.add_stream("libx264", rate=fps)
    st.width, st.height, st.pix_fmt = 160, 96, "yuv444p"
    st.options = {"g": "50", "crf": "0"}   # keyframes every 5s, so seeking is exercised
    for i in range(fps * dur):
        arr = np.zeros((96, 160, 3), dtype=np.uint8)
        arr[:, :, 0], arr[:, :, 1], arr[:, :, 2] = _encode_idx(i)
        container.mux(st.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")))
    container.mux(st.encode())
    container.close()

    t = np.arange(0, 600, SAMPLE_INTERVAL_S)
    state = np.where(t < 200, "wet", np.where(t < 400, "drying", "dry"))
    labels = pd.DataFrame({
        "session_time_s": t, "state": state, "band": state,
        "W_smooth": np.linspace(1, 0, len(t)), "slope": -0.001, "n_running": 18,
    })

    plan = attach_labels(plan_samples(build_blocks(labels)), labels)
    man = extract(vid, plan, offset, tmp / "out")
    man["err"] = man["video_time_s"] - (man["session_time_s"] - offset)

    bad = 0
    for _, r in man.sample(min(40, len(man)), random_state=0).iterrows():
        px = np.array(Image.open(tmp / "out" / r["file"]))
        if abs(_decode_idx(px) - round(r["video_time_s"] * fps)) > 1:
            bad += 1

    print(f"\n  frames written:  {len(man)}")
    print(f"  timestamp error: {man.err.min():.4f} -> {man.err.max():.4f}s "
          f"(frame period {1 / fps:.3f}s)")
    print(f"  pixel vs pts:    {bad} mismatches in 40 sampled")

    assert (man.err >= -1e-6).all(), "FAIL: grabbed a frame BEFORE the requested time"
    assert man.err.max() < 1.0 / fps + 1e-3, "FAIL: drift exceeds one frame period"
    assert man.video_time_s.is_monotonic_increasing, "FAIL: frames out of order"
    assert man.file.nunique() == len(man), "FAIL: duplicate output filenames"
    assert bad == 0, "FAIL: written JPEG does not match its manifest timestamp"

    # A crop that silently stops happening looks exactly like a crop that is
    # working -- the frames are still frames. Assert the geometry, or the
    # timing tower quietly comes back and takes the label with it.
    exp_w = 160 - int(round(160 * CROP_LEFT_FRAC))
    got = Image.open(tmp / "out" / man.file.iloc[0]).size
    print(f"  crop applied:    160x96 -> {got[0]}x{got[1]} "
          f"(left {CROP_LEFT_FRAC:.0%} removed)")
    assert got == (exp_w, 96), f"FAIL: crop not applied -- want {(exp_w, 96)}, got {got}"

    try:
        extract(vid, plan, -9999.0, tmp / "out2")
        raise AssertionError("FAIL: a nonsense offset was accepted")
    except SystemExit:
        pass

    print("\n  PASS -- frame-accurate, in order, and a bad offset is caught not guessed.")


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", help="labels_<year>_<gp>_<session>.csv")
    ap.add_argument("--align", help="align_<tag>.csv from read_lap_counter.py "
                                    "(highlights: per-frame alignment, no offset)")
    ap.add_argument("--video", help="race video file")
    ap.add_argument("--offset", type=float,
                    help="session time (s) corresponding to video t=0")
    ap.add_argument("--out", help="output dir (default data/frames/<tag>)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, touch no video")
    ap.add_argument("--probe", action="store_true", help="dump frames to find the offset")
    ap.add_argument("--rate", action="append", default=[], metavar="STATE=FPS",
                    help="override a sampling rate, e.g. --rate drying=3.0")
    ap.add_argument("--limit", type=int, help="stop after N frames (for a quick check)")
    ap.add_argument("--crop-left", type=float, default=CROP_LEFT_FRAC, metavar="FRAC",
                    help=f"fraction of width cut off the left to drop the timing "
                         f"tower (default {CROP_LEFT_FRAC}; 0 disables)")
    ap.add_argument("--selftest", action="store_true",
                    help="verify the seek/decode walk against a synthetic video")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if args.align:
        if not args.video:
            raise SystemExit("--align needs --video")
        al = pd.read_csv(args.align)
        al = al[al["usable"] & al["W_smooth"].notna()].copy()
        if al.empty:
            raise SystemExit(f"{args.align} has no usable aligned frames")
        al["plan_state"] = al["state"]
        tag = Path(args.align).stem.replace("align_", "")
        out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "frames" / tag

        print(f"  {len(al)} aligned frames ({al.state.value_counts().to_dict()})")
        if args.dry_run:
            print("  dry run -- no frames written.")
            return

        print(f"  extracting to {out_dir}  (crop_left={args.crop_left})")
        manifest = extract(args.video, al.sort_values("video_time_s"), None,
                           out_dir, limit=args.limit, crop_left=args.crop_left)
        manifest["race"] = tag
        dest = out_dir / "manifest.csv"
        manifest.to_csv(dest, index=False)
        print(f"\n  wrote {len(manifest)} frames + {dest}")
        for state, n in manifest["state"].value_counts().items():
            print(f"    {state:<10} {n:>6}")
        return

    if not args.labels:
        raise SystemExit("--labels, --align, or --selftest is required")

    for override in args.rate:
        state, _, fps = override.partition("=")
        if state not in RATE_FPS:
            raise SystemExit(f"unknown state {state!r}; expected one of {sorted(RATE_FPS)}")
        RATE_FPS[state] = float(fps)

    labels = load_labels(args.labels)
    tag = Path(args.labels).stem.replace("labels_", "")
    out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "frames" / tag

    blocks = build_blocks(labels)
    plan = attach_labels(plan_samples(blocks), labels)

    print(f"  {len(labels)} label rows -> {len(blocks)} state blocks")

    if args.probe:
        if not args.video:
            raise SystemExit("--probe needs --video")
        probe(args.video, out_dir.parent / f"{tag}_probe", labels)
        return

    duration = None
    if args.video and not args.dry_run:
        _, _, duration = open_video(args.video)

    summarise(plan, tag, offset=args.offset, duration=duration)

    if args.dry_run:
        print("\n  dry run -- no frames written.")
        return

    if not args.video:
        raise SystemExit("\n  need --video (or pass --dry-run)")
    if args.offset is None:
        raise SystemExit("\n  need --offset. Run --probe first to find it.")

    print(f"\n  extracting to {out_dir}  (crop_left={args.crop_left})")
    manifest = extract(args.video, plan, args.offset, out_dir, limit=args.limit,
                       crop_left=args.crop_left)

    manifest_path = out_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"\n  wrote {len(manifest)} frames + {manifest_path}")
    print("\n  state mix actually written:")
    for state, n in manifest["state"].value_counts().items():
        print(f"    {state:<10} {n:>6}  ({n / len(manifest) * 100:.1f}%)")
    print("\n  NEXT: open a handful of frames and check they are trackside shots.")
    print("  Broadcast cuts to cockpits, garages and replays -- those are noise.")


if __name__ == "__main__":
    sys.exit(main())
