#!/usr/bin/env python3
"""
tyre_guide.py  --  which tyre for which track, from evidence rather than opinion.

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
Two different questions hide inside "which tyres for this track", and this
project can only answer one of them from its own model:

  WET / INTERMEDIATE / SLICK   a condition call. `model/advice.py` makes it from
                               W and its slope, and that is what the ViT predicts.
                               A track does not have an answer here -- the weather
                               on the day does.

  SOFT / MEDIUM / HARD         a degradation and strategy call. Driven by surface
                               abrasiveness, lateral load and temperature. The
                               wetness model knows NOTHING about it, and nothing
                               in this repo does.

So this script does not "recommend" a dry compound. It reports **what the field
actually ran**, per circuit, from FastF1 -- which is the strongest evidence
available -- alongside the conditions our own labels recorded. Read it as a race
engineer's reference, not as a model output.

THE TRAP IN THE COMPOUND NAMES
------------------------------
Pirelli nominates three of C1-C5 per event, and FastF1 reports them as SOFT /
MEDIUM / HARD **relative to that nomination**. A 2024 Monza HARD is C3; a Monaco
HARD is C3 too but the SOFT there is C5. So stint lengths are comparable WITHIN a
race and only loosely across them, and "SOFT" is not one rubber. Every row here
is therefore per-event, and the aggregate columns say `n_events` so you can see
how thin the evidence is.

Usage
-----
    python scripts/tyre_guide.py
    python scripts/tyre_guide.py --out data/labels/tyre_guide.csv
"""

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from model.advice import recommend  # noqa: E402
from scripts.build_labels import (  # noqa: E402
    INTER_COMPOUNDS,
    SLICK_COMPOUNDS,
    WET_COMPOUNDS,
)

# Reuse build_labels' sets rather than a second list. 2018-19 ran HYPERSOFT /
# ULTRASOFT / SUPERSOFT, and a hardcoded [SOFT, MEDIUM, HARD] silently dropped
# 447 of 2018 German's 1,252 laps -- the row read "0% hard" when really a third
# of the race was on a compound the list had never heard of.
DRY = ["SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT"]
WETS = sorted(INTER_COMPOUNDS | WET_COMPOUNDS)
assert set(DRY) == SLICK_COMPOUNDS, "DRY drifted from build_labels.SLICK_COMPOUNDS"


def parse_tag(tag):
    """'2024_EmiliaRomagna_R' -> (2024, 'Emilia Romagna', 'R')"""
    m = re.match(r"^(\d{4})_(.+)_([A-Z]+)$", tag)
    if not m:
        return None
    year, gp, sess = int(m.group(1)), m.group(2), m.group(3)
    gp = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", gp)
    return year, gp, sess


def session_tyres(tag, cache):
    """Compound usage and stint lengths for one race, from the FastF1 cache."""
    import fastf1

    parsed = parse_tag(tag)
    if parsed is None:
        return None
    year, gp, sess = parsed
    fastf1.Cache.enable_cache(cache)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = fastf1.get_session(year, gp, sess)
        s.load(laps=True, telemetry=False, weather=False, messages=False)
    laps = s.laps
    if laps is None or len(laps) == 0:
        return None

    comp = laps["Compound"].fillna("UNKNOWN")
    total = len(laps)
    out = {
        "total_laps": total,
        "unknown_frac": float((comp == "UNKNOWN").mean()),
        "used_wet": bool((comp == "WET").any()),
        "used_inter": bool((comp == "INTERMEDIATE").any()),
        "slick_share": float(comp.isin(DRY).sum() / total) if total else 0.0,
        "wet_share": float(comp.isin(WETS).sum() / total) if total else 0.0,
        "legacy_soft_share": float(
            comp.isin(["SUPERSOFT", "ULTRASOFT", "HYPERSOFT"]).sum() / total) if total else 0.0,
    }
    stints = (laps.assign(Compound=comp)
                  .groupby(["Driver", "Stint", "Compound"]).size()
                  .reset_index(name="laps"))
    for c in DRY + WETS:
        sub = stints[stints["Compound"] == c]
        out[f"{c.lower()}_lap_share"] = float((comp == c).sum() / total) if total else 0.0
        out[f"{c.lower()}_stints"] = int(len(sub))
        out[f"{c.lower()}_median_stint"] = float(sub["laps"].median()) if len(sub) else np.nan
    return out


def label_conditions(tag, labels_dir):
    """What our own tyre-derived labels say the track did."""
    path = Path(labels_dir) / f"labels_{tag}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    w = pd.to_numeric(df.get("W_smooth"), errors="coerce").dropna()
    if w.empty:
        return None
    slope = pd.to_numeric(df.get("slope"), errors="coerce")
    states = df["state"].dropna() if "state" in df else pd.Series(dtype=str)
    # advice for the wettest moment of the session -- the call that mattered
    i = w.idxmax()
    call = recommend(df.at[i, "state"] if "state" in df else None,
                     None if slope is None or pd.isna(slope.get(i)) else float(slope.get(i)),
                     float(w.loc[i]))
    return {
        "W_min": round(float(w.min()), 3),
        "W_max": round(float(w.max()), 3),
        "W_mean": round(float(w.mean()), 3),
        "states_seen": "/".join(sorted(set(states)) or ["unknown"]),
        "peak_call": call["tyre"] or "no change",
        "peak_headline": call["headline"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--cache", default="./f1_cache")
    ap.add_argument("--out", default="data/labels/tyre_guide.csv")
    ap.add_argument("--md", default="TYRE_GUIDE.md",
                    help="also write a readable reference generated from the same data")
    args = ap.parse_args()

    tags = sorted(d.name for d in Path(args.frames).iterdir()
                  if d.is_dir() and not d.name.startswith("_")
                  and (d / "manifest.csv").exists())
    print(f"  {len(tags)} races\n")

    rows = []
    for tag in tags:
        cond = label_conditions(tag, args.labels)
        try:
            tyres = session_tyres(tag, args.cache)
        except Exception as exc:
            print(f"    {tag}: FastF1 unavailable ({type(exc).__name__})")
            tyres = None
        if cond is None and tyres is None:
            continue
        parsed = parse_tag(tag)
        rows.append({"tag": tag,
                     "year": parsed[0] if parsed else None,
                     "circuit": parsed[1] if parsed else tag,
                     **(cond or {}), **(tyres or {})})
        print(f"    {tag:<24} done", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\n  wrote {args.out}  ({len(df)} races)")

    # ---- readable summary ------------------------------------------------
    wetish = df[(df["used_wet"] | df["used_inter"]).fillna(False)]
    print(f"\n  WET-WEATHER TYRES WERE USED AT {len(wetish)} OF {len(df)} RACES")
    print(f"    {'race':<26}{'W max':>7}{'inters':>8}{'wets':>7}   call at the wettest point")
    for _, r in wetish.sort_values("W_max", ascending=False).iterrows():
        print(f"    {r['tag']:<26}{r.get('W_max', float('nan')):>7.2f}"
              f"{'yes' if r.get('used_inter') else '-':>8}{'yes' if r.get('used_wet') else '-':>7}"
              f"   {r.get('peak_call', '?')}")

    print("\n  DRY COMPOUND USAGE BY CIRCUIT  (share of racing laps; per event, "
          "since SOFT/MEDIUM/HARD are relative to each event's nomination)")
    print(f"    {'circuit':<18}{'ev':>4}{'slick':>7}{'wet':>6}{'soft':>7}{'med':>6}"
          f"{'hard':>6}{'legacy':>8}{'med stint':>11}{'hard stint':>11}")
    g = df.groupby("circuit").agg(
        events=("tag", "size"),
        slick=("slick_share", "mean"), wet=("wet_share", "mean"),
        soft=("soft_lap_share", "mean"), medium=("medium_lap_share", "mean"),
        hard=("hard_lap_share", "mean"), legacy=("legacy_soft_share", "mean"),
        med_stint=("medium_median_stint", "mean"),
        hard_stint=("hard_median_stint", "mean"))
    for c, r in g.sort_values("wet", ascending=False).iterrows():
        def f(v):
            return "  -  " if pd.isna(v) else f"{v:5.1f}"
        print(f"    {c:<18}{int(r.events):>4}{r.slick*100:>6.0f}%{r.wet*100:>5.0f}%"
              f"{r.soft*100:>6.0f}%{r.medium*100:>5.0f}%{r.hard*100:>5.0f}%"
              f"{r.legacy*100:>7.0f}%{f(r.med_stint):>11}{f(r.hard_stint):>11}")

    print("\n  Read the dry columns as what teams DID, not what the model says --")
    print("  nothing in this repo predicts dry compound. See the module docstring.")

    if args.md:
        write_markdown(df, g, wetish, Path(args.md))
        print(f"  wrote {args.md}")


def write_markdown(df, by_circuit, wetish, path):
    """The same numbers, as a reference someone can actually read."""
    L = ["# Tyre guide — which tyre, and on what evidence", "",
         "*Generated by `scripts/tyre_guide.py`. Do not hand-edit — re-run it.*", "",
         "## Two different questions", "",
         '**"Which tyre for this track" splits in two, and this project only models '
         "one of them.**", "",
         "| question | answer comes from | does this repo model it? |",
         "|---|---|---|",
         "| wet / intermediate / slick | the *conditions on the day* | **yes** — the ViT "
         "predicts W, `model/advice.py` turns W and its slope into the call |",
         "| soft / medium / hard | surface abrasiveness, load, temperature | **no** — "
         "nothing here predicts dry compound |", "",
         "So the dry-compound table below reports **what the field actually ran**. It is "
         "evidence, not a recommendation from the model.", "",
         "## 1. The condition call — what the model actually decides", "",
         "Thresholds are the state machine's own (`THRESH_DAMP=0.30`, `THRESH_WET=0.70`), "
         "so they cannot drift apart from it.", "",
         "| W (wetness) | trend | call | why |", "|---|---|---|---|",
         "| ≥ 0.70 | rising or steady | **full wets** | intermediates aquaplane above this |",
         "| 0.30–0.70 | rising | **intermediates** | slicks lose grip before it looks flooded |",
         "| 0.30–0.70 | steady | **intermediates** | surface holding, no crossover signal |",
         "| 0.30–0.70 | falling | **hold** | drying, but slicks still premature |",
         "| < 0.30 | falling | **slicks** | dry line forming; early costs a lap, late costs several |",
         "| < 0.30 | steady | **slicks** | no weather action |", "",
         "## 2. Wet-weather exposure by race", "",
         f"Wet or intermediate tyres appeared at **{len(wetish)} of {len(df)}** races.", "",
         "| race | peak W | inters | full wets | call at the wettest point |",
         "|---|---|---|---|---|"]
    for _, r in wetish.sort_values("W_max", ascending=False).iterrows():
        L.append(f"| {r['tag']} | {r.get('W_max', float('nan')):.2f} | "
                 f"{'yes' if r.get('used_inter') else '—'} | "
                 f"{'yes' if r.get('used_wet') else '—'} | {r.get('peak_call', '?')} |")

    L += ["", "## 3. What the field ran, per circuit", "",
          "`slick` and `wet` are shares of all racing laps; the gap to 100% is laps FastF1 "
          "reports as `UNKNOWN` (2021 Belgian is entirely unknown, which is why Belgian "
          "looks short). Stint lengths are median laps per stint.", "",
          "> ⚠️ **`SOFT`/`MEDIUM`/`HARD` are relative to each event's Pirelli nomination.** "
          "Three of C1–C5 are picked per race, so a Monza HARD and a Monaco SOFT are "
          "different rubber. Compare *within* a row, not down a column. `legacy` is "
          "2018–19 HYPERSOFT/ULTRASOFT/SUPERSOFT.", "",
          "| circuit | events | slick | wet | soft | med | hard | legacy | med stint | hard stint |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    def fmt(v):
        return "—" if pd.isna(v) else f"{v:.0f}"
    for c, r in by_circuit.sort_values("wet", ascending=False).iterrows():
        L.append(f"| {c} | {int(r.events)} | {r.slick*100:.0f}% | {r.wet*100:.0f}% | "
                 f"{r.soft*100:.0f}% | {r.medium*100:.0f}% | {r.hard*100:.0f}% | "
                 f"{r.legacy*100:.0f}% | {fmt(r.med_stint)} | {fmt(r.hard_stint)} |")

    L += ["", "## How to read this", "",
          "- **A high `wet` share means the circuit has form for rain in this sample**, not "
          "that it will rain. One or two events is not a climate.",
          "- **A high `hard` share with long stints** suggests an abrasive, high-degradation "
          "surface where teams stretched a stint.",
          "- **`events` is the sample size, and it is small** — most circuits appear once. "
          "Treat a single-event row as an anecdote.",
          "- The `call at the wettest point` column is `model/advice.py` applied to the "
          "*tyre-derived* W, not to a model prediction. It is what the ground truth implies, "
          "which is the ceiling the vision model is aiming at.", "",
          "## In the app", "",
          "The same data is served per race at `GET /races/{tag}/tyres` and rendered "
          "under the tyre call in the dashboard, labelled *What the field ran here* so it "
          "cannot be read as the model's recommendation.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
