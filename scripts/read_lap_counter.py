#!/usr/bin/env python3
"""
read_lap_counter.py  --  Step 2a. Aligns highlight footage to session time.

Highlights are cuts, so `video_time = session_time - offset` does not hold:
minute 3 might be lap 8 and minute 4 might be lap 40. There is no offset to
find. But the broadcast prints where you are on screen, so we read it.

Three formats show up in 2019-2025 footage, all top-left:

    LAP           two-line, 2019-2021 era
    46 / 64
    LAP 21 / 44   one-line, 2022+ era
    RACE 9:48     TIMED race (2022 Monaco ran to the clock, not the lap count)

Two things make this harder than it sounds, and both are handled here:

1. THE SEPARATOR IS NOT RELIABLE. easyocr reads '46/64' as '46164' and
   '9:48' as '9.48'. We do not try to fix the OCR -- we already know the
   total lap count from FastF1, so the leading digits get disambiguated
   against it ('9144' with 44 laps is lap 9, not lap 91).

2. A THIRD OF THE FRAMES ARE REPLAYS. A replay shows an EARLIER moment, so
   labelling it with the current lap's W is simply wrong -- and it is wrong
   in the worst way, because it looks fine. The broadcast flags them with a
   REPLAY badge, so we read that too and drop those frames.

Usage
-----
    python scripts/read_lap_counter.py --video "data/raw/....mp4"
    python scripts/read_lap_counter.py --all          # every race that needs it
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from survey_races import parse_video_name  # noqa: E402

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[1]

# The counter lives top-left in every era. Fractions of frame size, so this
# survives whatever resolution the file happens to be.
CROP = (0.00, 0.00, 0.30, 0.16)
UPSCALE = 2               # easyocr is materially better on upscaled small text
OCR_CONF = 0.30

LAP_RE = re.compile(r"LAP\s*[:\-]?\s*(\d{1,6})", re.I)
CLOCK_RE = re.compile(r"\b(\d{1,2})[.:](\d{2})\b")
REPLAY_RE = re.compile(r"REPLA?Y", re.I)


# --------------------------------------------------------------------------
# PARSING
# --------------------------------------------------------------------------


def decode_lap(digits, total_laps):
    """
    '39144' with 44 total laps -> 39.   '9144' -> 9.   '46164' with 64 -> 46.

    The separator may have been read as a digit, so take the longest leading
    run that is still a legal lap number. Ambiguous cases ('4144' could be
    lap 41 or lap 4) are left to the monotonic filter downstream -- one bad
    reading among neighbours that disagree gets dropped.
    """
    for k in (2, 1):
        if len(digits) >= k:
            v = int(digits[:k])
            if 1 <= v <= total_laps:
                rest = digits[k:].lstrip("1lI|/.:")
                exact = rest == str(total_laps)
                return v, exact
    return None, False


def parse_text(text, total_laps):
    """One OCR result -> (lap, countdown_s, is_replay, confident)."""
    if REPLAY_RE.search(text):
        return None, None, True, False

    m = LAP_RE.search(text)
    if m:
        lap, exact = decode_lap(m.group(1), total_laps)
        if lap is not None:
            return lap, None, False, exact

    # timed race: 'RACE 9:48' -> 588 seconds remaining
    if re.search(r"\bRACE\b", text, re.I):
        c = CLOCK_RE.search(text)
        if c:
            return None, int(c.group(1)) * 60 + int(c.group(2)), False, True

    return None, None, False, False


def longest_non_decreasing(values):
    """
    Indices of the longest non-decreasing subsequence.

    Highlights run broadly forwards, so the lap counter should climb. A
    misread that says lap 91 in the middle of the twenties cannot be part of
    the longest climbing run, so it falls out without needing a threshold.
    """
    if not values:
        return []
    tails, prev, idx = [], [-1] * len(values), []
    for i, v in enumerate(values):
        pos = np.searchsorted([values[t] for t in tails], v, side="right")
        if pos == len(tails):
            tails.append(i)
        else:
            tails[pos] = i
        prev[i] = tails[pos - 1] if pos > 0 else -1
    k = tails[-1]
    while k != -1:
        idx.append(k)
        k = prev[k]
    return sorted(idx)


# --------------------------------------------------------------------------
# TIMING LOOKUP
# --------------------------------------------------------------------------


def leader_lap_map(year, gp, session_code, cache):
    """
    lap number -> the session-time window during which the leader was on it.

    The on-screen counter tracks the LEADER, so that is whose clock we want.
    """
    import fastf1

    fastf1.Cache.enable_cache(cache)
    s = fastf1.get_session(year, gp, session_code)
    s.load(laps=True, telemetry=False, weather=False, messages=False)

    laps = s.laps.copy()
    laps["start_s"] = laps["LapStartTime"].dt.total_seconds()
    grp = laps.groupby("LapNumber")["start_s"].min().dropna().sort_index()

    out = pd.DataFrame({"lap": grp.index.astype(int), "t_start": grp.values})
    out["t_end"] = out["t_start"].shift(-1)
    out.loc[out.index[-1], "t_end"] = laps["Time"].dt.total_seconds().max()
    out["t_mid"] = (out["t_start"] + out["t_end"]) / 2
    return out, int(out["lap"].max()), laps["Time"].dt.total_seconds().max()


# --------------------------------------------------------------------------
# OCR PASS
# --------------------------------------------------------------------------


def scan_video(video_path, reader, total_laps, interval_s, limit=None):
    import av

    container = av.open(str(video_path))
    stream = container.streams.video[0]
    stream.thread_type = "AUTO"
    duration = float(container.duration / 1_000_000)
    tb = float(stream.time_base)

    times = np.arange(0, duration, interval_s)
    if limit:
        times = times[:limit]

    rows = []
    for n, want in enumerate(times):
        container.seek(int(want / tb), stream=stream, backward=True)
        frame = None
        for f in container.decode(stream):
            if f.pts is None or float(f.pts * tb) < want:
                continue
            frame = f
            break
        if frame is None:
            break

        img = frame.to_image()
        W, H = img.size
        crop = img.crop((int(CROP[0] * W), int(CROP[1] * H),
                         int(CROP[2] * W), int(CROP[3] * H)))
        crop = crop.resize((crop.width * UPSCALE, crop.height * UPSCALE))

        found = reader.readtext(np.array(crop), detail=1)
        text = " ".join(t for _, t, c in found if c >= OCR_CONF)
        lap, countdown, is_replay, exact = parse_text(text, total_laps)

        rows.append({
            "video_time_s": float(frame.pts * tb),
            "text": text[:80],
            "lap_read": lap,
            "countdown_s": countdown,
            "is_replay": is_replay,
            "exact": exact,
        })
        if (n + 1) % 60 == 0:
            print(f"    {n + 1}/{len(times)} frames scanned")

    container.close()
    return pd.DataFrame(rows)


def resolve(scan, lapmap, race_end_s, labels):
    """OCR readings -> a session time per frame, then a label."""
    df = scan.copy()
    # These arrive holding Nones, so they are object dtype; arithmetic on them
    # silently yields object and merge_asof then refuses the join.
    for c in ("lap_read", "countdown_s"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["session_time_s"] = np.nan

    # 1. timed-race countdown is absolute -- trust it directly
    has_cd = df["countdown_s"].notna()
    df.loc[has_cd, "session_time_s"] = race_end_s - df.loc[has_cd, "countdown_s"]

    # 2. lap readings, after throwing out anything that breaks the climb
    lapped = df[df["lap_read"].notna() & ~df["is_replay"]]
    keep_idx = []
    if len(lapped):
        order = lapped.sort_values("video_time_s")
        vals = order["lap_read"].astype(int).tolist()
        keep = longest_non_decreasing(vals)
        keep_idx = order.index[keep].tolist()
        mid = dict(zip(lapmap["lap"], lapmap["t_mid"]))
        df.loc[keep_idx, "session_time_s"] = [
            mid.get(int(v), np.nan) for v in df.loc[keep_idx, "lap_read"]
        ]

    df["lap_kept"] = df.index.isin(keep_idx)
    df["session_time_s"] = pd.to_numeric(df["session_time_s"], errors="coerce")
    df["usable"] = df["session_time_s"].notna() & ~df["is_replay"]

    lab = labels[["session_time_s", "W_smooth", "state", "band"]].dropna(
        subset=["session_time_s"]).sort_values("session_time_s")
    ok = df[df["usable"]].sort_values("session_time_s")
    if len(ok):
        # merge_asof returns a fresh RangeIndex -- carry the original row ids
        # through as a column, or the labels land on the wrong frames and every
        # value still looks perfectly plausible.
        merged = pd.merge_asof(ok.reset_index(), lab, on="session_time_s",
                               direction="nearest", tolerance=30.0).set_index("index")
        for c in ["W_smooth", "state", "band"]:
            df.loc[merged.index, c] = merged[c]
    return df


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------


def process(video_path, args, reader):
    parsed = parse_video_name(Path(video_path))
    if not parsed:
        print(f"  skip (cannot parse name): {Path(video_path).name}")
        return None
    year, gp = parsed
    tag = f"{year}_{gp}_{args.session}".replace(" ", "")

    labels_path = REPO_ROOT / "data" / "labels" / f"labels_{tag}.csv"
    if not labels_path.exists():
        print(f"  skip (no labels): {labels_path.name}")
        return None

    print(f"\n  {year} {gp}")
    lapmap, total_laps, race_end = leader_lap_map(year, gp, args.session, args.cache)
    print(f"    {total_laps} laps, race ends at {race_end / 60:.1f} min")

    scan = scan_video(video_path, reader, total_laps, args.interval, args.limit)
    out = resolve(scan, lapmap, race_end, pd.read_csv(labels_path))

    dest = REPO_ROOT / "data" / "labels" / f"align_{tag}.csv"
    out.to_csv(dest, index=False)

    n = len(out)
    print(f"    frames scanned : {n}")
    print(f"    replay         : {out.is_replay.sum():>4}  ({out.is_replay.mean() * 100:.0f}%)")
    print(f"    lap read       : {out.lap_read.notna().sum():>4}"
          f"  (kept {out.lap_kept.sum()} after monotonic filter)")
    print(f"    countdown read : {out.countdown_s.notna().sum():>4}")
    print(f"    USABLE         : {out.usable.sum():>4}  ({out.usable.mean() * 100:.0f}%)")
    if out.usable.any():
        u = out[out.usable]
        print(f"    session span   : {u.session_time_s.min() / 60:.1f} -> "
              f"{u.session_time_s.max() / 60:.1f} min")
        print(f"    states         : {u.state.value_counts().to_dict()}")
    print(f"    wrote {dest.name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="one video file")
    ap.add_argument("--all", action="store_true",
                    help="every race in race_survey.csv flagged needs_alignment")
    ap.add_argument("--videos", default="data/raw")
    ap.add_argument("--session", default="R")
    ap.add_argument("--cache", default="./f1_cache")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between OCR samples")
    ap.add_argument("--limit", type=int, help="stop after N frames (quick check)")
    ap.add_argument("--redo", action="store_true",
                    help="re-scan races that already have an align_*.csv")
    ap.add_argument("--gpu", choices=["auto", "on", "off"], default="auto",
                    help="use CUDA for OCR (default: auto-detect)")
    args = ap.parse_args()

    import easyocr

    if args.gpu == "auto":
        try:
            import torch
            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False
    else:
        use_gpu = args.gpu == "on"

    print(f"loading OCR ... (gpu={use_gpu})")
    if not use_gpu:
        print("  running on CPU -- roughly 7.6 min per video. On CUDA this is "
              "closer to 30s, so it is worth checking torch.cuda.is_available().")
    reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    if args.video:
        targets = [Path(args.video)]
    elif args.all:
        survey = pd.read_csv(REPO_ROOT / "data" / "labels" / "race_survey.csv")
        want = set(survey[survey.needs_alignment].tag)
        targets, done = [], []
        for p in sorted(Path(args.videos).glob("**/*.mp4*")):
            parsed = parse_video_name(p)
            if not parsed:
                continue
            tag = f"{parsed[0]}_{parsed[1]}_{args.session}".replace(" ", "")
            if tag not in want:
                continue
            # ~7.6 min of OCR per video, so a resumed run must not start over
            if not args.redo and (REPO_ROOT / "data" / "labels" / f"align_{tag}.csv").exists():
                done.append(tag)
                continue
            targets.append(p)
        print(f"{len(targets)} videos to scan"
              + (f"  ({len(done)} already done, skipping)" if done else ""))
    else:
        raise SystemExit("pass --video <file> or --all")

    for path in targets:
        try:
            process(path, args, reader)
        except Exception as exc:
            print(f"  FAILED {path.name}: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    sys.exit(main())
