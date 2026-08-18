#!/usr/bin/env python3
"""
survey_races.py  --  works out which videos actually need frame alignment.

The insight this exists to exploit:

    A race where W never changes does not need alignment at all.

If the whole field ran slicks from lights out to flag, then every frame of
that video is W = 0, no matter which lap the editor cut to. You do not need
to know where in the race a frame came from -- you already know the answer.
Same at the other end: 2021 Spa ran two laps behind a safety car on full
wets, so every frame of it is W = 1.

Alignment is only needed for races where W MOVES. Those are the ones where
"which lap is this?" changes the label, and those are the only ones worth
pointing an OCR lap-reader at.

So: run the tyre-derived label pipeline over every race we have video for,
measure how much W actually travels, and sort the videos into

    FLAT   -> label the whole file with one number, zero alignment work
    VARIES -> needs per-frame alignment (OCR the lap counter)

Usage
-----
    python scripts/survey_races.py --videos data/raw
    python scripts/survey_races.py --videos data/raw --session R --out data/labels
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_labels as bl  # noqa: E402

from model.temporal import SAMPLE_INTERVAL_S  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# How far W has to travel before a race is worth aligning. Below this the
# whole video gets one label and we move on.
FLAT_RANGE = 0.05

# Two naming schemes live in data/raw, because gdown renamed most of the folder
# on the way down but left a few files under their original YouTube titles.
# Both must parse. A name that does not parse is skipped SILENTLY by --all, so
# a regex that only knows one scheme quietly drops races -- which is how 33 of
# 36 videos went missing once, all of them looking like a clean empty run.
RACE_RE = re.compile(r"(20\d{2})\s+(.+?)\s+Grand\s+Prix", re.I)
RACE_RE_SNAKE = re.compile(r"^(20\d{2})_(.+?)_GP$", re.I)


def parse_video_name(path):
    """
    'Race Highlights _ 2022 Japanese Grand Prix.mp4' -> (2022, 'Japanese')
    '2023_Mexico_City_GP.mp4'                        -> (2023, 'Mexico City')

    Underscores become spaces so the tag built downstream
    (f"{year}_{gp}_{session}".replace(" ", "")) lands on the same string either
    way -- '2023_MexicoCity_R' -- and keeps matching the existing labels CSVs.
    """
    m = RACE_RE.search(path.stem)
    if m:
        return int(m.group(1)), m.group(2).strip()

    m = RACE_RE_SNAKE.match(path.stem)
    if m:
        return int(m.group(1)), m.group(2).replace("_", " ").strip()

    return None


def survey_one(year, gp, session_code, cache, out_dir):
    """Build labels for one race and report how much W moves."""
    import fastf1

    fastf1.Cache.enable_cache(cache)
    s = fastf1.get_session(year, gp, session_code)
    s.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = s.laps
    t_end = laps["Time"].dt.total_seconds().max()
    t = np.arange(0, t_end, SAMPLE_INTERVAL_S)

    df = bl.build_field_timeline(laps, t)
    df = bl.apply_pit_lag(df)
    df = bl.add_derived_columns(df)
    df = bl.join_weather(df, s.weather_data)

    tag = f"{year}_{gp}_{session_code}".replace(" ", "")
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f"labels_{tag}.csv", index=False)

    run = df[(df.n_running > 0) & df.W_smooth.notna()]
    if run.empty:
        raise ValueError("no running laps with a usable W")

    w = run.W_smooth
    states = [s for s in run.state.unique() if s != "unknown"]
    return {
        "tag": tag,
        "W_min": w.min(),
        "W_max": w.max(),
        "W_range": w.max() - w.min(),
        "W_mean": w.mean(),
        "run_min": len(run) * SAMPLE_INTERVAL_S / 60,
        "states": ",".join(sorted(states)),
        "n_laps": len(laps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/raw", help="folder of race videos")
    ap.add_argument("--session", default="R")
    ap.add_argument("--cache", default="./f1_cache")
    ap.add_argument("--out", default="data/labels", help="where to write per-race CSVs")
    # NOT '**/*.mp4' -- some files are named '....mp4(Also Dry, Damp, Drying)',
    # and a strict .mp4 glob drops them without a word. They are wet races.
    ap.add_argument("--glob", default="**/*.mp4*")
    args = ap.parse_args()

    videos = sorted(Path(args.videos).glob(args.glob))
    if not videos:
        raise SystemExit(f"no videos matched {args.videos}/{args.glob}")

    out_dir = Path(args.out) if args.out else None
    rows, failed = [], []

    print(f"{len(videos)} videos found\n")
    for path in videos:
        parsed = parse_video_name(path)
        if not parsed:
            failed.append((path.name, "could not parse year/GP from filename"))
            continue
        year, gp = parsed
        folder = path.parent.name
        print(f"  {year} {gp:<18} ({folder}) ... ", end="", flush=True)
        try:
            info = survey_one(year, gp, args.session, args.cache, out_dir)
        except Exception as exc:
            print("FAILED")
            failed.append((path.name, f"{type(exc).__name__}: {exc}"))
            continue
        info["video"] = path.name
        info["folder"] = folder
        info["needs_alignment"] = info["W_range"] >= FLAT_RANGE
        rows.append(info)
        print(f"W {info['W_min']:.2f}-{info['W_max']:.2f}  "
              f"{'VARIES' if info['needs_alignment'] else 'flat'}")

    if not rows:
        raise SystemExit("\nnothing surveyed successfully.")

    df = pd.DataFrame(rows).sort_values(["needs_alignment", "W_range"], ascending=[False, False])
    survey_path = REPO_ROOT / "data" / "labels" / "race_survey.csv"
    survey_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(survey_path, index=False)

    varies = df[df.needs_alignment]
    flat = df[~df.needs_alignment]

    print(f"\n{'=' * 72}")
    print(f"NEEDS ALIGNMENT ({len(varies)}) -- W moves, so the lap matters")
    print(f"{'=' * 72}")
    print(f"  {'race':<26} {'folder':<16} {'W range':>9}  states")
    for _, r in varies.iterrows():
        print(f"  {r.tag:<26} {r.folder:<16} {r.W_min:.2f}-{r.W_max:.2f}  {r.states}")

    print(f"\n{'=' * 72}")
    print(f"FLAT ({len(flat)}) -- one label for the whole file, no alignment")
    print(f"{'=' * 72}")
    for label, grp in flat.groupby(flat.W_mean.round(1)):
        print(f"  W = {label:.1f}  ({len(grp)} races): "
              + ", ".join(sorted(g.tag for _, g in grp.iterrows()))[:160])

    if failed:
        print(f"\n{'=' * 72}")
        print(f"FAILED ({len(failed)})")
        for name, why in failed:
            print(f"  {name}\n     {why}")

    print(f"\n  wrote {survey_path}")
    print(f"\n  {len(varies)} of {len(rows)} videos need an OCR lap-reader.")
    print(f"  The other {len(flat)} can be labelled wholesale right now.")


if __name__ == "__main__":
    sys.exit(main())
