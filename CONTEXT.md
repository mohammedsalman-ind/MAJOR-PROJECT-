# Weather Whiplash — build context

Handoff doc. Originally written 2026-08-08, moving from a Snapdragon X / ARM laptop
(no CUDA) to a machine with a GPU.

## ⚠️ Provenance — read before trusting any number below

This doc has been through two hands and one full dataset change.

- Commit `c1238c6` (initial) — written on the **ARM laptop**: labels, temporal,
  extract_frames, survey_races, read_lap_counter.
- Commit `1ac7cbf` onward — written by **someone else on the GPU machine**:
  train_head, predict, shot_filter, rscd_probe, and a 434-line rewrite of this doc.

**The §6/§7 result tables were computed on a 35-race / 4,434-frame dataset that no
longer exists in this repo.** The artifacts actually on disk come from a later
41-race / 5,682-frame run that was never written up. Numbers were re-derived from
the committed OOF CSVs on **2026-08-08** and corrected in place below.

Sections marked **[STALE — not recomputed]** describe the old dataset and have not
been re-measured. Do not quote them. Everything else in §3, §6 and §7 has been
verified against the files on disk.

---

## 1. What this is

Detect what an F1 track surface is doing from race video: `dry / damp / wet / drying / wetting`.

The central problem: **"drying" is a direction, not a look.** A single frame of a damp
track and a drying track are the same picture. You only know it's drying by comparing
against a minute ago. So the system splits in two:

| part | job |
|---|---|
| **ViT** (image model) | one frame → **W**, a wetness scalar in [0, 1] |
| **State machine** (`model/temporal.py`) | W over time → `dry/damp/wet/drying/wetting` via W's slope |

**The ViT never learns "drying".** It only learns W. Every state comes out of the
state machine downstream. This matters for everything below — it's why edited
highlight footage is usable as training data at all.

### Where labels come from

No hand-labelling. The field's tyre choice *is* a continuous wetness estimate:

```
W_field(t) = (1.0*n_wet + 0.5*n_inter + 0.0*n_slick) / n_running
```

That's ~20 race engineers continuously estimating the surface, on the same 0–1 scale
the ViT predicts. FastF1 gives it for free. Its slope is the drying/wetting signal.

---

## 2. Repo layout

```
weather-whiplash/
  scripts/
    build_labels.py       tyre-derived W ground truth for one race  [DONE, --selftest passes]
    survey_races.py       which races need frame alignment          [DONE]
    read_lap_counter.py   OCR the broadcast lap counter             [DONE, all 18 aligned @1.0s]
    extract_frames.py     video → JPEGs + manifest                  [DONE, --selftest + --align both verified]
    cache_features.py     frozen-DINOv2 embedding cache             [DONE, --gpu auto]
    train_head.py         ridge head + classify3 + eval + sweep     [DONE, --selftest passes]
    shot_filter.py        zero-shot CLIP track-visibility filter    [DONE — drops 12%, barely helps]
    rscd_probe.py         RSCD transfer probe                       [DONE — tested and REJECTED]
    predict.py            video → W → state, the full chain         [DONE, verified 2026-08-08]
    push_to_hub.py        publish dataset + model to HF Hub         [DONE]
    prune_audited.py      drop audit-rejected rows from a cache      [DONE]
    validate_pit_timing.py  held-out states vs real pit windows      [DONE — negative result, see WHATS_LEFT §1]
  model/
    temporal.py           THE SHARED STATE MACHINE                  [DONE]
    w_head.joblib         trained Ridge head + preprocessing bundle
    __init__.py
  hub/
    README_dataset.md     dataset card (carries the corrected numbers)
    README_model.md       model card
  backend/                FastAPI inference API                     [DONE 2026-08-08]
    services/embed_cache.py   on-disk embedding cache (149x on a repeat)
    main.py               app, lifespan, CORS
    config.py             settings + the HONEST performance figures
    schemas.py            request/response models
    services/             model registry, inference, jobs, dataset
    routers/              health, predict, races
    README.md             endpoints, design decisions, measured timings
  frontend/               React + Vite UI                            [DONE, rebuilt 2026-08-09]
    src/App.jsx           shell + job orchestration
    src/pages/            Home, Dashboard, Decision
    src/components/       Sidebar, Topbar, HowItWorks, RaceGallery,
                          VideoDrop, Honesty
    src/components/widgets/   9 dashboard widgets
    src/styles.css        design tokens from the AI Race Month deck
    README.md             how to run, design decisions
  model/advice.py         tyre recommendation rules (server-side, shared)
  data/
    raw/                  41 videos, 10.1 GB         (gitignored)
    labels/               41 labels_*.csv + race_survey.csv + 18 align_*.csv
    frames/               41 races, 5682 extracted; 5657 after the audit  (gitignored)
    features/             DINOv2 embeddings + OOF tables  (gitignored, untracked)
    rscd_sample/          1503 RSCD images             (gitignored, third-party licence)
  f1_cache/               FastF1 cache               (gitignored)
  requirements.txt
  .gitignore
```

`scripts/cache_features.py` was written as the *no-GPU* workaround — see §8, it is
now the main path rather than a fallback (see §7.4b for why that turned out to be
the right architecture on the merits).

### Repo hygiene

**Fixed 2026-08-09:**

- ~~`data/features/` gitignored but tracked~~ — untracked now. The `.gitignore`
  patterns themselves were broken: a trailing `# comment` on the same line as a
  pattern is **part of the pattern**, not a comment, so `data/features/` and
  `data/rscd_sample/` never matched anything. Comments moved to their own lines,
  and `*.mp4` widened to `*.mp4*` to catch the `....mp4(Also Dry, Damp, Drying)`
  names from §5.9.
- ~~`data/frames/_filter_check/`~~ — stray scratch dir, removed.
- ~~Four stray `labels_*.csv/png` in the repo root~~ — Monaco, Suzuka and
  Zandvoort were md5-identical duplicates of files already under `data/labels/`
  (filed there under Grand Prix rather than circuit names), so they were deleted.
  **Istanbul was the only unique one** and moved to
  `data/labels/labels_2021_Istanbul_R.csv`; it has no matching video or frame dir.
- ~~Three duplicate source videos~~ — `data/raw/` held both `X.mp4` and
  `X copy.mp4` for 2019 German, 2020 Turkish and 2022 Monaco, about 717 MB. This
  was the explanation for the long-standing 44-videos-but-41-races gap: 44 − 3 =
  41, exactly what was extracted. Deleted; `data/raw/` is 41 files.
- ~~`race_survey.csv` stale~~ — regenerated, 40 rows for 40 surveyed videos
  (2021 Belgian still fails with "No usable laps", which is correct: it ran two
  laps behind a safety car).

**Still open:**

- 48 MB of `.npy` remains in git **history** — untracking does not rewrite it.
  Removing it needs `filter-repo` and a force push, so **not** on `main` or a
  live branch. Park it until everyone has pushed.

### `model/temporal.py` — read this first

`ema`, `rolling_slope`, `classify_band`, `derive_states`, plus `derive_temporal()`
which wires them in the correct order. **Both the label generator and the live
inference path import from here**, so the ground-truth pipeline and the live pipeline
run byte-identical logic. When Friday's validation disagrees with reality, that's the
classifier being wrong — not two drifted copies of the state machine.

Call `derive_temporal(w_series, times_s, interval_s)`, not the four primitives
directly. The order (smooth *before* slope, band off the *smoothed* series) is part of
the contract and is the bit most likely to be subtly wrong in a second implementation.

---

## 3. The data

**41 videos, 10.1 GB**, 1080p, ~8 min each. Official F1 race highlights,
2018–2025, downloaded via NewPipe → Google Drive → `gdown`. One video per race.

*(Was 36 when this section was first written, then 44 — but three of those 44
were literal duplicates (`X copy.mp4`), which is why 44 videos only ever
produced 41 extracted races. Deleted 2026-08-09; see §2.)*

Drive folder: `https://drive.google.com/drive/folders/1p_AoCrQmwNmkjFfIwlBS_h06YhsHnYcV`

```bash
python -c "import gdown; gdown.download_folder('https://drive.google.com/drive/folders/1p_AoCrQmwNmkjFfIwlBS_h06YhsHnYcV', output='data/raw', quiet=False)"
```

(gdown flattens the Drive subfolders. The old condition folders are gone and don't
matter — `race_survey.csv` carries that information now, derived from data rather
than memory.)

**Two naming schemes coexist in `data/raw/` — this bit the pipeline, see §5.9.**
gdown did not merely strip the `(Also Dry, Damp, Drying)` suffixes; it renamed 33 of
the 36 files to `2022_Japanese_GP.mp4`. Three kept their original YouTube titles
(`Copy of 2019 German Grand Prix_ Race Highlights.mp4`, 2020 Turkish, 2022 Monaco).
`parse_video_name` in `survey_races.py` now matches both and all 36 resolve.

### Track coverage: 24/24 complete

All 24 calendar rounds, plus Istanbul (2020 Turkish) and Hockenheim (2019 German) =
**26 tracks** — counted over the original 36 videos. The 8 added since can only have
increased circuit coverage, so "24/24 complete" still holds; the 26 figure is a
lower bound, not re-counted.

### Condition coverage — race-minutes  **[STALE — not recomputed]**

| | dry | damp | wet | drying | wetting |
|---|---|---|---|---|---|
| race-minutes | 2501 | 635 | **45** | **82** | 52 |
| tracks with any | 25 | 12 | 5 | 12 | 8 |

⚠️ Measured over the original 36 videos and never regenerated after 8 more were
added. `race_survey.csv` is likewise 40 rows against 44 videos. **For actual frame
yield use the verified table in §6, not this one** — this is race-minutes of
*footage available*, which was always a weaker proxy anyway.

**These are race-minutes, not footage-minutes.** An 8-min highlight covers ~8% of a
~100-min race, though editors over-sample the dramatic wet parts.

`wet` is the scarce class — modern F1 red-flags rather than running full wets.

### The alignment split — the key structural fact

`extract_frames.py` assumes `video_time = session_time - offset`. That holds for a
continuous broadcast. **Highlights are cuts** — minute 3 might be lap 8, minute 4 lap 40.
There is no single offset and no offset function.

But: **a race where W never changes needs no alignment at all.** If the whole field ran
slicks flag to flag, every frame is W=0 regardless of which lap the editor cut to.

| | count | what it needs |
|---|---|---|
| **flat** (W=0 all race) | 22 | one label for the whole file, zero alignment |
| **varies** | 18 | OCR the lap counter → lap → session time → W |
| **2021 Belgian** | 1 | pipeline errors ("no usable laps") — 2 laps behind a safety car. Correct behaviour. Everyone on full wets → label W=1.0 wholesale |

✅ **The 2021 Belgian shortcut was load-bearing, and has now been audited**
(2026-08-09, §7.6). **The W=1.0 value is correct** — FastF1's race control log for
the session carries `EXTREME TIRES MUST BE FITTED`, and the tyres in the frames are
visibly full wets. But 25 of the 110 frames showed no road surface and were dropped,
so the wholesale label now supplies **85 of 157 `wet` frames — 54% of the class**,
down from 60%.

Best single video: **2019 German** — W ranges 0.00→1.00 and it's the only race in the
collection containing all five states.

---

## 4. What's done and verified

### `build_labels.py`
Tyre → W → per-5s labels + PNG. `--selftest` builds a synthetic wet→inter→slick race
and asserts `drying` emerges from the slope. Passes.

### `survey_races.py`
Runs the label pipeline over every video, measures how far W travels, sorts into
flat/varies. Writes `data/labels/race_survey.csv` — **this is the source of truth for
which races need what.**

### `extract_frames.py`
Video → JPEGs + `manifest.csv` (W, state, band, both clocks per frame).
Stored frames are **373×256** — the left 18% is cropped off to remove the broadcast
timing tower, which occludes a sixth of every image and, in the 2022+ layout, prints
the tyre compound W is derived from. See §7.2.

**Per-state sampling rates** are the important part:
```
dry 0.20   damp 0.20   wet 1.00   drying 1.50   wetting 2.00   unknown 0 (skipped)
```
Because the label interval (5s) isn't the frame rate (25fps), rare states can be sampled
harder. Over the original 4 label races this turned a 9:1 wall-clock imbalance into
**1.5:1, ~10,500 frames, ~359 MB**. Class balance is a knob here, not something inherited.

`--selftest` builds a synthetic video encoding each frame's index into its pixels and
checks the decoded picture against the manifest. Guards the failure mode that matters:
a seek bug doesn't crash, it hands you the wrong frame with a plausible timestamp.

### `read_lap_counter.py`
OCR the broadcast lap counter to align highlight frames. **All 18 done, at
`--interval 1.0` → `data/labels/align_*.csv`.** See §6 for yields.

Three graphic formats, all top-left:
- `LAP` / `46 / 64` — two-line, 2019–2021
- `LAP 21 / 44` — one-line, 2022+
- `RACE 9:48` — **timed races** (2022 Monaco ran to the clock). Maps straight to session
  time, no lap lookup needed.

Two things it handles that aren't obvious:

1. **The separator is unreliable.** easyocr reads `46/64` as `46164`, `9:48` as `9.48`.
   Don't fight the OCR — FastF1 already gives the total lap count, so leading digits
   disambiguate against it (`9144` with 44 laps = lap 9, not 91).
2. **~23% of frames are replays.** A replay shows an *earlier* moment, so labelling it
   with the current lap's W is wrong in the worst way — it looks fine. The broadcast
   prints a `REPLAY` badge; those frames are read and dropped.

Bad reads are filtered by longest-non-decreasing-subsequence over lap numbers.
Highlights run forwards, so a misread of lap 91 among the twenties can't belong to the
longest climbing run and falls out with no threshold to tune.

Verified on 2019 German: **44% of frames align**, every lap maps to exactly one W, and
the progression is the real race (lap 1 W=1.00 wet → lap 8 drying → lap 27 W=0.21 dry →
lap 29 wetting as the rain returned).

---

## 5. Bugs found and fixed — do not reintroduce

1. **`ema(ignore_na=True)` does not return NaN for NaN input — it holds the last value
   flat.** 2022 Suzuka was red-flagged ~2 hours; W froze at 0.980, slope went to zero,
   and the state machine committed **1,511 rows / 126 minutes of `damp` over an empty
   pit lane**. Fixed with `.where(valid)` in `derive_temporal`. Suzuka's `damp` went
   1968 → 450.
2. **`extract_frames.extract()`**: rebuilding `container.decode()` per target raises
   `EOFError` once the stream ends. Hold one generator, recreate only on seek.
3. **`read_lap_counter.resolve()`**: `pd.merge_asof` returns a fresh RangeIndex, so
   `df.loc[merged.index]` scattered labels onto rows 0..n-1. Output looked entirely
   plausible and was wrong. Caught only because four frames reading lap 1 came back with
   different W values. Carry the original index through explicitly.
4. **`countdown_s` / `lap_read` hold `None`** → object dtype → arithmetic silently yields
   object → `merge_asof` refuses the join. Coerce with `pd.to_numeric`.
5. **`*.mp4` glob missed files named `....mp4(Also Dry, Damp, Drying)`** — silently, and
   they were wet races. Glob is `**/*.mp4*`. (Moot after gdown cleaned the names, but the
   pattern stays.)
6. **Test harness gotcha:** solid-colour frames don't survive h264 — channels drift ~±2.
   The synthetic-video test quantises to steps of 8 so rounding can't corrupt the index.
7. **`parse_video_name` matched only the original YouTube titles** (`RACE_RE` wants
   `... Grand Prix`), but gdown had renamed 33 of 36 files to `2022_Japanese_GP.mp4`.
   `--all` calls `continue` on an unparsed name, so `read_lap_counter.py --all` walked
   past 10 of the 11 videos it had work to do on and exited looking like a clean,
   successful, fully-resumed run. Same silent-skip shape as #5 — a glob or a parser
   that misses is invisible unless something counts what it *should* have matched.
   Fixed with a second regex; verified all 36 parse and 35 land on an existing
   `labels_*.csv` (the miss is 2021 Belgian, which correctly has none — see §3).

---

## 6. What's left

### ~~Immediate — finish alignment~~ — DONE 2026-08-08
**All 18 races that need alignment have an `align_*.csv`, all at `--interval 1.0`.**
```bash
python scripts/read_lap_counter.py --all --interval 1.0 --gpu auto
```
Resumable (skips races that already have `align_*.csv`; `--redo` forces). Note
`--video <file>` skips the resume check entirely, which is how the first three were
redone without re-running the other ten. Usable-frame rate is 31–74%, mostly 55–70%.

The three originally done at 2.0 were re-run at 1.0 and their yields doubled cleanly
(2019 German `wet` 12→24, 2020 Turkish `wet` 11→22) — a useful consistency check that
the finer interval samples the same footage rather than drifting.

### Extractable frames per state  **[STALE — superseded by the verified table below]**

The old 13-aligned-race figures (`1368 / 1311 / 507 / 128 / 72`, total 3386) are
left out here because the extraction has since been redone over 18 aligned races.
Use the verified totals below.

`unknown` rows carry NaN `W_smooth` and are dropped by the filter — verified, no
`unknown` frames reach the dataset even though align mode ignores `RATE_FPS`.

Note that `drying` is scarcer than `wetting`, which inverts the race-minutes table
in §3 — and `drying` is the state the whole project is named for.

### ~~Then — the integration gap~~ — DONE, this was already written
`extract_frames.py --align` exists and works. It reads the align CSV, keeps
`usable == True` rows with a non-null `W_smooth`, and `extract()` uses their per-frame
`video_time_s` directly instead of an offset. Output frames are named by *video* time,
because in align mode many frames share one lap and therefore one session time —
naming by session time would silently collapse them to one file per lap.

Verified: `--align data/labels/align_2019_German_R.csv --dry-run` plans 109 frames
across all five states.

⚠️ **Align mode does not use `RATE_FPS`.** It takes every usable OCR sample as-is and
never calls `plan_samples`. So the per-state class-balance knob in §4 applies *only to
the 22 flat races, which are all W=0 dry*. For the 13 varying races — the only source
of `wet`/`drying`/`wetting` — frame yield is set by the OCR `--interval` instead.
That is why alignment is being re-run at `--interval 1.0` rather than 2.0.

⚠️ Minor: `--align --dry-run` never opens the video, so it accepts a `--video` path
that does not exist. Fine for planning, misleading if you take it as validation.

### ~~Extract the frame dataset~~ — DONE, re-verified 2026-08-08

**5,657 frames, 41 races, 373×256.** Counted directly off
`data/features/facebook__dinov2-base/index.csv`. (Was 5,682 until the 2021 Belgian
audit of 2026-08-09 dropped 25 frames showing no road surface — §7.6. The 110
frame *files* are still on disk; their `W_smooth` is blanked in the manifest, so
`cache_features.py` reproduces the exclusion.)

| dry | damp | wetting | wet | drying |
|---|---|---|---|---|
| 3113 | 1661 | 598 | **157** | **128** |
| 37 races | 16 | 9 | **4** | **6** |

`dry:wet` is **19.8:1** — better than the 33.6:1 recorded for the old dataset,
because `wet` grew from 72 to 157 while `dry` grew far less. `drying` did not move
(128 then, 128 now) but is spread over 6 races instead of concentrating.

`dry` was sampled at **0.10, not the 0.20 in §4** — the flat races are distinct
circuits and that variety is the main defence against the model learning track
identity instead of wetness, so they were thinned rather than dropped. Re-running
flat races is pure video decode with no OCR, so the rate is cheap to revisit.

⚠️ The aligned/flat source split is **not** re-derivable from what is on disk:
`race_survey.csv` accounts for 40 races (22 flat + 18 varying) but 41 were
extracted. Regenerate `race_survey.csv` before relying on that breakdown.

**Flat-race `session_time_s` in the manifest is fiction.** Those races use
`--offset <green flag>`, which maps racing onto the video linearly — and highlights
are cuts, so video minute 5 is not session minute 5. Only `W`/`state` are meaningful
for them, and they are meaningful precisely because W never moves. Do not feed
flat-race `session_time_s` to anything temporal.

### First W model — frozen DINOv2 + ridge head, 2026-08-08

`scripts/cache_features.py` (now GPU-enabled — `main()` never passed `embed()` a
device, so it always ran on CPU) then `scripts/train_head.py`.
5,657 frames → 1536-dim dinov2-base features (34 MB). (5,682 were extracted;
the 2021 Belgian audit removed 25 — see §7.6.)

⚠️ **`data/features/facebook__dinov2-small/features.npy` is stale**: (4544, 768),
from the older extraction, and **not row-comparable** with the dinov2-base cache
(5657, 1536). Only good for reproducing the old backbone comparison, and
kept deliberately unfiltered — see its `STALE.md`.

### Accuracy — re-derived from the committed OOF tables, 2026-08-08

Race-grouped 5-fold, every frame scored out-of-fold.

| | **unfiltered** (headline) | shot-filtered |
|---|---|---|
| n frames | **5657** | 4991 |
| **MAE** | **0.1677** | 0.1692 |
| **R²** | **0.3157** | 0.3226 |
| baseline: predict the mean | 0.2408 | 0.2465 |
| baseline: predict zero | 0.2186 | 0.2317 |

Real signal, and modest — about **23% better than always guessing zero**.

> ✅ **Fixed 2026-08-09.** There used to be a generic `oof_predictions.csv` that
> held whichever run went last, so an unfiltered run silently replaced a filtered
> one and the next reader compared numbers measured on different subsets. It bit
> twice. `train_head.py` now derives the filename from the run's own config —
> `oof_predictions_{filtered,unfiltered}.csv`, `oof_classify3_{...}.csv` — so the
> two can no longer overwrite each other. `--out` overrides. **Quote the
> unfiltered column.**

| state | n | races | MAE | mean pred | mean true |
|---|---|---|---|---|---|
| dry | 3113 | 37 | 0.125 | 0.130 | 0.009 |
| damp | 1661 | 16 | 0.215 | 0.320 | 0.499 |
| wetting | 598 | 9 | 0.151 | 0.254 | 0.278 |
| drying | 128 | 6 | 0.222 | 0.315 | 0.474 |
| **wet** | **157** | **4** | **0.539** | **0.428** | **0.967** |

**The model has collapsed toward the middle and never predicts the top of the
range.** On `wet` it predicts 0.428 against a true 0.967 — *worse than a constant
0.5 would be*. This is what §7.3 predicted: with 4.1% of mass above W=0.6, hugging
the dense region is the error-minimising strategy, and the optimiser found it.

**Read it as: reliably says "dry", coin-flip on "damp", blind to "wet".** For a
system whose purpose is catching weather transitions, the working part is the part
that was least needed.

*(The band-accuracy and ±0.20 tables previously here were measured on the old
4,434-frame dataset. Removed rather than left to be misread.)*

### The shipped model: `model/w_head.joblib`

```
head ridge   alpha 1000.0   backbone facebook/dinov2-base   feature_dim 1536
grouping race   n_races 41   n_train 4991   shot_filtered True
cv_mae 0.1692   cv_r2 0.3226   crop_left_frac 0.18   short_side 256
```

It is a **Ridge regressor**, not the 3-class head — despite `classify3` existing in
`train_head.py`. Confirmed by loading the bundle: there is no `mode` key.

⚠️ Two things follow from `shot_filtered: True`:

1. **The shipped model was trained on the filtered 4,991-frame subset**, and its
   stored `cv_mae` of 0.1692 was measured on that same easier subset. Not
   comparable to the 0.1677 unfiltered headline.
2. **`predict.py` prints that 0.1692 to the user** as the model's accuracy, which
   overstates performance on arbitrary frames. Fix before anything user-facing
   surfaces it.

**Leakage, measured:** the naive random-frame split reports MAE 0.1267 — **24%
better than the truth**, from the same features and the same head (re-measured
2026-08-09 on the post-audit 5,657 frames; was quoted as 0.1353 / 17% on an earlier
dataset). Run `--show-leak` to reproduce. Not catastrophic, but it is free credibility lost, and
it would have been the number in the writeup.

### Grouping is a ladder, not a binary — 2026-08-08  **[numbers STALE, conclusion holds]**

`train_head.py --blocks {race,gap,shot}`. Measured on the old 4,544-frame dataset
and **not recomputed on the current 5,657**. The *ordering* is the finding and it is
structural, so it survives; treat the absolute MAEs as historical.

| grouping | groups | MAE | R² | wet MAE | wet mean pred (true 0.97) |
|---|---|---|---|---|---|
| shot (camera cuts) | 1599 | 0.1671 | 0.366 | 0.488 | 0.484 |
| gap (sampling gaps) | 1171 | 0.1754 | 0.308 | 0.547 | 0.424 |
| **race (default)** | 36 | **0.1843** | **0.266** | 0.555 | 0.417 |

Monotonic: every step toward coarser grouping scores worse. That is the shape of
residual shared context. Holding out one Spa *shot* still leaves 25 other Spa shots
in training — same weather, same track, same light, minutes apart. Independent by
the letter of the grouping, not in any way that matters.

**So `race` is the default.** It is the only one that answers what deployment asks:
can this read a session it has never seen? Quote 0.1843. Use `shot` for
lower-variance A/B comparisons during development, never for a headline.

### Shot-cut detection — `assign_shots()`

Splits blocks at camera cuts using cosine distance between consecutive frames'
cached embeddings. Calibration: frames 10s apart (different shots by construction)
sit at median distance 0.479, frames 1s apart at 0.135 — two clean populations, so
`CUT_TH = 0.40` between them. 2021 Belgian goes from 1 block to 18 shots over its 85
surviving frames (32 over all 110 before the §7.6 audit), which is how F1 broadcast
actually cuts.

A second pass merges adjacent shots back when their *mean* embeddings agree, since
a real cut changes the scene and stays changed while a transient (a car flashing
past a static camera) returns to it. Merge-back reclaims only ~3% of cuts, which is
itself evidence the cuts are real.

**What it is for:** measuring diversity honestly (`wet` is 28 distinct shots, not
157) and, next, as the unit for the §7.1 noise filter — classify a shot once rather
than a frame at a time. **Not** for the split; see the ladder above.

### Model sweep — 2026-08-08. Three levers tried, all near-exhausted.  **[numbers STALE]**

`train_head.py --sweep`, race-grouped, **4,544 frames — the old dataset, not
recomputed.** The three conclusions below are qualitative and still stand (the
classify3 result above independently corroborates #2), but do not quote these MAEs.

| backbone | head | weight | MAE | balanced MAE | R² | wet MAE |
|---|---|---|---|---|---|---|
| small | ridge | none | 0.1843 ±.015 | 0.2753 | 0.266 | 0.555 |
| small | ridge | density | 0.2251 ±.019 | 0.2734 | −0.058 | 0.500 |
| small | hgb | none | 0.1938 ±.019 | 0.2900 | 0.232 | 0.599 |
| small | hgb | density | 0.2058 ±.024 | 0.2671 | 0.194 | 0.566 |
| **base** | **ridge** | **none** | **0.1764 ±.015** | 0.2732 | **0.309** | 0.554 |
| base | ridge | density | 0.2003 ±.018 | 0.2724 | 0.111 | 0.520 |
| base | hgb | none | 0.1979 ±.017 | 0.2921 | 0.198 | 0.611 |
| base | hgb | density | 0.2099 ±.023 | 0.2808 | 0.160 | 0.604 |

**1. Bigger backbone: small real gain.** base vs small, ridge/none, compared
*pairwise on identical folds* (comparing means is useless — the gap is half the
fold spread): base wins 4/5 folds, mean +0.0079, **t = 2.59 at 4 df**, just under
the 2.78 needed for p<0.05. Probably real, definitely small. Costs 2× the
embedding dims and throws `LinAlgWarning` on ridge at 1536-dim.

**2. Density weighting: redistributes error, does not reduce it.** It does what
it says — wet predictions rise 0.417→0.472, wet MAE 0.555→0.500 — but *balanced*
MAE, the metric it exists to move, goes 0.2753→0.2734. That is 0.7% against a
±0.019 fold spread, i.e. nothing. It buys the wet end by selling the dry end at
roughly 1:1.

   This kills a hypothesis worth recording: the model under-called wetness, and I
   assumed the loss shape was to blame. If it were, reweighting would have moved
   balanced error. **It didn't — so the limit is the features and the data, not
   the objective.**

**3. Nonlinearity: actively worse.** `hgb` loses to ridge on every backbone and
both weightings. Consistent with a small effective sample size; extra capacity has
nothing to feed on.

**Best config: `--features data/features/facebook__dinov2-base --blocks race`,
ridge, no weighting.** Total gain from all tuning: MAE 0.1843 → 0.1764, ~4%.

### Shot filter — built, and it barely matters. `scripts/shot_filter.py`

Zero-shot CLIP (`openai/clip-vit-base-patch32`) against track-visible vs
crowd/garage/podium/graphics prompts, decided **per shot** rather than per frame.
Spot-checked by eye: correctly drops pit-crew and grandstand shots, keeps
trackside and pit-lane, and the borderline calls (tight car close-ups where the
tarmac is a thin blurred strip) fall the right way.

**It drops 12%, not the ~30% estimated in §7.1** — that estimate came from a
7-frame sample and was too high. Correct the number, keep the concern.

Matched comparison on the *same* 4,994 clean evaluation frames — training on
filtered data vs training on everything:

| trained on | MAE | R² | balanced | wet MAE |
|---|---|---|---|---|
| all frames | 0.1715 | 0.315 | 0.2912 | 0.5464 |
| filtered only | 0.1698 | 0.317 | 0.2834 | 0.5340 |

**1.0%, inside the ±0.012 fold spread.** Filtering the *training* set is not
worth much. Most of the apparent gain from a filtered run is just scoring on an
easier subset — do not quote a filtered MAE against an unfiltered one.

### RSCD: tested and rejected. `scripts/rscd_probe.py`

Fit a linear dry/wet/water probe on 1,500 balanced RSCD asphalt images embedded
with the *same* dinov2-base backbone, applied it to F1 frames it never saw.
Probe is sound in its own domain (74.9% 3-class, chance 33%).

| subset | AUC W>0.5 | AUC W>0.8 | Spearman |
|---|---|---|---|
| all F1 frames | 0.639 | 0.651 | 0.184 |
| track-visible only | 0.652 | 0.647 | 0.215 |
| *F1-trained probe, same features* | *0.779* | *0.590* | — |

Two findings, pulling opposite ways:

- **At the wet extreme RSCD beats F1's own labels (0.651 vs 0.590)** with zero F1
  exposure, because it has 500 standing-water examples and F1 has ~44 wet shots.
- **But transfer overall is poor.** Spearman 0.22, and per-race it rates a bone-dry
  2023 Austrian (0.202) wetter than a drenched 2021 Spa (0.349 against true 1.0).

The gating hypothesis — that frames without visible road unfairly handicap a
road-texture probe — is **wrong**: filtering to track-visible frames moves AUC by
±0.01. The domain gap is real, not framing. Dashcam-at-3-metres does not transfer
to broadcast telephoto.

**Verdict: do not spend a day fine-tuning on RSCD.** A linear probe is a floor
rather than a ceiling, so this is not proof it could never work — but nothing here
justifies the cost, and the wet-end result is better read as "F1 has almost no wet
data" than as "RSCD transfers".

### ~~Still untried: classifying §7.3's three modes~~ — DONE, and it does not help

`train_head.py --mode classify3`: logistic regression on low/mid/high bins split at
the state machine's own `THRESH_DAMP=0.3 / THRESH_WET=0.7`, `class_weight=balanced`,
race-grouped, n=4,991. Verified from `oof_classify3_filtered.csv`:

| metric | value |
|---|---|
| accuracy | **0.7039** |
| majority-class baseline | 0.5832 |
| low recall | 0.819 |
| mid recall | 0.583 |
| **high recall** | **0.068** |
| W reconstructed from class probabilities, MAE | 0.1977 |

**Reframing as classification does not fix the wet problem** — high recall is 6.8%,
and reconstructed-W MAE (0.1977) is *worse* than the regressor's 0.1677. This
corroborates the density-weighting result below: the limit is the features and the
data, not the objective or the output parameterisation. Two independent attempts to
buy the wet end have now failed the same way.

**That closes the cheap modelling options.** Remaining paths are all data-side:
more `wet` footage or external supervision. Auditing the labels we have is now
done — 2021 Belgian was the 60%-of-the-class suspect, and it held up (§7.6). The
numbers moved slightly in the model's favour and none of the conclusions changed.


### Two-stage gate + wet-only head — 2026-08-09. Works. Not shipped.

The regressor's failures are one phenomenon, not two: fitting predictions against
truth gives **`pred = 0.130 + 0.370*W`**. The dry floor (0.13) and the wet ceiling
(0.50) are the same shrinkage. Confirmed it is *not* the regulariser — the slope
stays ~0.37 at alpha 1, 10, 100, 1000. The signal runs out, not the penalty.

So: gate first, then regress. Gate target `W > 0.05`, race-grouped OOF, logistic
on DINOv2 features, sample-weighted by label confidence. Stage 2 is the same ridge
head retrained on water-positive frames only. Gating is a ramp on gate probability,
`clip((p-a)/(b-a), 0, 1)`, which beat both hard-zeroing and plain `p*W`.

| | baseline | ramp a=0.70 b=0.85 + wet-only |
|---|---|---|
| MAE | 0.1677 | **0.1385** |
| R² | **0.3157** | 0.1643 |
| Dry FPR (dry frame predicted >=0.3) | 6.72% | **4.81%** |
| dry mean prediction | 0.125 | **0.026** |
| High-W recall (W>0.7 predicted >=0.4) | 54.7% | **72.4%** |
| band accuracy | 72.94% | **74.74%** |

Better on five of six; **R² is the one regression** and it is real — hard/ramp
gating swaps many small errors for fewer large ones, which MAE rewards and squared
error punishes. If anything downstream consumes squared error, check it first.
(`soft p * wet-only` recovers R² to 0.350, above baseline, but gives back the dry
and recall gains.)

**Oracle check:** replacing the learned gate with the true dry/water label gives
MAE 0.0668, R² 0.741, band accuracy 87.9%. The gate is the bottleneck by a wide
margin — but see the ceiling below before reading that as available headroom.
Recall caps at 83.5% even with a perfect gate, so the residual is stage 2.

### What is actually limiting the gate — 2026-08-09  **[the important one]**

Gate AUC is 0.811. That number is **an artefact of label ambiguity, not a
measure of the features.** Sliced by how unambiguous the label is:

| labels kept | n | gate AUC |
|---|---|---|
| all frames (as scored today) | 5657 | 0.811 |
| drop 0.05 < W < 0.20 | 5279 | 0.829 |
| drop 0.00 < W < 0.45 | 3541 | 0.859 |
| **unambiguous only (W=0 or W>0.9)** | **2767** | **0.981** |

`W = 0.0717` means ~1.4 of 20 drivers on inters. That is a claim about *strategy*,
not about whether that patch of asphalt is wet — but the gate is scored as if it
were certain. The gate agrees with the label almost perfectly when the label means
something (98.1%) and disagrees exactly where it does not. **Chasing gate AUC
toward 1.0 is fitting tyre strategy, including its known biases.**

**Night races are a separate, total failure.** Not a bias — an absence of signal:

| | n | error rate @0.5 | gate AUC |
|---|---|---|---|
| day | 5184 | 24.9% | 0.830 |
| **night / floodlit** | **473** | **37.8%** | **0.495** |

Chance is 0.500. 2022 Singapore alone is 187 frames with a 74% error rate — the
gate calls DRY on 136 of its 159 water-labelled frames. Note this is a *different*
question from the dry-false-positive analysis, which correctly found night frames
are **not** predicted wetter (0.115 vs 0.130). Both hold: night frames are not
biased wet, the model simply cannot tell either way.

Training the gate on unambiguous labels only lifts night AUC **0.470 -> 0.725**,
at the cost of overall AUC (0.813 -> 0.762). Confidence-weighting the labels
instead gives the best overall (0.8195) but does not fix night. One linear head on
these features cannot do both.

### The other three `wet` races: audited, nothing to fix — 2026-08-09

All **72** `wet` frames outside 2021 Belgian reviewed by eye, shot by shot.
**Every one shows road surface. Nothing dropped, nothing retrained, no published
number changes.** Records in `data/labels/audit_{2019_German,2020_Turkish,2022_Monaco}_R.csv`.

| race | wet frames | shots | verdict |
|---|---|---|---|
| 2019_German_R | 24 | 1 | all keep — Hockenheim start, full-width spray, standing water |
| 2020_Turkish_R | 22 | 4 | all keep — Istanbul trackside and helicopter, soaked asphalt |
| 2022_Monaco_R | 26 | 5 | all keep — pit lane with standing water, onboards, hairpin |

**This is the useful result: the Belgian problem was Belgian-specific.** That race
was 60% non-racing footage because it never actually raced — two laps behind a
safety car, then a red flag, so the highlight is mostly crowd, garage and race
control. A race that ran has a highlight full of racing. No systemic defect.

**But it did surface something about the shot filter.** All 72 are kept, and
correctly — yet **4 of them score `p_track < 0.50` individually, and 2 below
0.30**:

| frame | p_track | shot_p | kept |
|---|---|---|---|
| 2022 Monaco t=78s | **0.045** | 0.74 | yes |
| 2022 Monaco t=100s | **0.118** | 0.76 | yes |
| 2022 Monaco t=95s | 0.395 | 0.76 | yes |
| 2022 Monaco t=94s | 0.399 | 0.76 | yes |

t=100 is a car on visibly wet track with the TAG Heuer boards behind it and scores
0.118. They survive only because `keep` is decided on the **shot mean**, not the
frame. **Per-frame filtering would have thrown away genuine wet track** — from the
scarcest class in the dataset. Pooling to the shot is doing real work; do not
"simplify" it to a per-frame threshold.

**Also found: `assign_shots` under-splits trackside sequences.** 2019 German's 24
frames are one shot, though the contact sheet shows ~6 distinct camera positions
across 24s. The cut detector *did* fire once (d=0.406 at t=28→29, above
`CUT_TH=0.40`) and the merge-back pass then undid it, because two trackside
cameras at the same circuit in the same weather have near-identical mean
embeddings. `CUT_TH` was calibrated on 2021 Belgian, which cuts between pit lane,
onboard, crowd and trackside — far coarser than camera changes inside one
continuous sequence. Consequence: **"`wet` is 28 distinct shots" is a lower
bound**, and real diversity is higher. Safe for splitting (under-splitting cannot
leak) but the diversity figure understates.

**Scope caveat:** only the `wet` frames of these races were reviewed, not all of
them, so the cleanliness treatment the `wet` class has now had — here and in the
Belgian audit — has not been applied to `dry`, `damp`, `wetting` or `drying`. A
full sweep would be ~5,500 frames.

### Weather as model features, and the two-stage head — 2026-08-09

The weather columns had sat unread in `labels_*.csv` since `build_labels.py` was
written. They are worth more than expected.

**Single-stage, weather concatenated onto the 1536-dim embedding**, race-grouped OOF:

| features | MAE | R² | wet MAE | dry FPR | high-W recall | band acc |
|---|---|---|---|---|---|---|
| DINOv2 only | 0.1677 | 0.3157 | 0.5388 | 6.72% | 54.7% | 72.94% |
| + all 4 weather | 0.1512 | 0.4222 | 0.5096 | 5.90% | 63.5% | 74.77% |
| **+ weather, no AirTemp** | **0.1508** | **0.4265** | 0.5099 | 5.86% | 63.5% | 74.88% |
| + weather without Rainfall | 0.1553 | 0.3932 | 0.5332 | 6.89% | 57.1% | 75.45% |
| + TrackTemp & Humidity only | 0.1529 | 0.4154 | 0.5383 | 6.31% | 55.3% | **76.26%** |

**The gain is not the rain flag.** `Rainfall` is the most label-correlated column
(+0.465) and the obvious objection, but TrackTemp+Humidity alone — two continuous
physical measurements, no boolean — still take R² from 0.316 to 0.415.
**`AirTemp` is dead weight**: dropping it measures slightly *better*, being
collinear with TrackTemp. Ship three columns.

**It fixes the slope, not the intercept.** `pred = 0.130 + 0.370*W` becomes
`0.123 + 0.458*W`. Exactly complementary to the gate, which fixes the intercept
and leaves the slope — so they compose.

**Composed: `scripts/train_two_stage.py`, `model/w_head_weather.joblib`.**
Gate AUC **0.816 → 0.901** with weather, more than every pooling, cropping and
tree-head experiment combined. Nested OOF, ramp chosen inside training folds:

| | baseline | select=dry_fpr (default) | select=mae |
|---|---|---|---|
| MAE | 0.1677 | **0.1227** | **0.1195** |
| R² | 0.3157 | **0.3661** | **0.3923** |
| dry FPR | 6.72% | **4.30%** | 8.15% |
| dry mean pred | 0.1252 | **0.0299** | 0.0455 |
| high-W recall | 54.7% | **70.6%** | **79.4%** |
| band accuracy | 72.94% | **76.40%** | **77.41%** |

`dry_fpr` beats the single-stage baseline on **every** metric. The ramp is an
operating point, not a fitted parameter, so the criterion is a product decision —
`mae` buys recall by spending dry false positives, which for a track-condition UI
is the wrong trade. Selecting the ramp on the outer fold instead of nested inflates
the numbers; the script reports nested only.

### What weather does NOT do — read before believing the table above

**It sets the level of a session. It does not track the lap.**

| column | between-race SD | within-race SD | ratio |
|---|---|---|---|
| TrackTemp | 10.086 | 0.915 | 0.09 |
| Humidity | 16.761 | 2.039 | 0.12 |
| Rainfall | 0.312 | 0.127 | 0.41 |

Leave-one-wet-circuit-out AUC is **0.699 → 0.693** with weather added: no gain.
Within a session the weather barely moves, so it cannot tell you the track is
drying — which is the question the product is named for. What it does is tell a
dry session from a wet one, and that is where the whole benchmark gain comes from.

**And an operator who can supply it already knows a lot of the answer.** This is
not leakage — race-grouped CV is honest, and the random-split check inflates by
25%, the same as the baseline's 24%, so weather adds no new leakage. But the
marginal value to a user who has just typed in "raining, 15 °C, 90% humidity" is
smaller than a 27% MAE cut suggests.

**Deployment consequence:** an uploaded clip has no session, so the weather head
**cannot serve the upload path at all**. `model/w_head.joblib` stays the fallback
and is untouched. `registry.predict_w(X, weather=None)` silently uses it;
`GET /model` reports both heads separately so nothing can quote the weather
head's error for a run it did not make.

### Stale-cache guard — 2026-08-09

`train_head.py` now reads every `data/labels/audit_*.csv` and **exits 1** if the
feature cache it was pointed at still contains frames an audit rejected.
`--allow-stale` overrides, for deliberately reproducing a historical result.

Two things prompted it. `DEFAULT_FEATURES` pointed at `facebook__dinov2-small`,
so a bare `python scripts/train_head.py` trained on a pre-audit 4,544-frame cache
and printed numbers comparable to nothing published — same silent-wrong-artifact
shape as the old generic `oof_predictions.csv`. Default is now `-base`.

The `-small` cache is kept **unfiltered on purpose**: filtering it would break the
historical small-vs-base comparison that is the only reason it exists, and
deleting it is irreversible because the 4,544-frame extraction predates the
current frame set. Guarded rather than changed. See its `STALE.md`.

### Exhausted on frozen DINOv2: pooling, crop, and tree heads — 2026-08-09

⚠️ **All negative. Do not re-run these.** The hypothesis was that `CLS || mean(all
256 patch tokens)` averages road together with sky, crowd and bodywork, so spatial
pooling should help. It does not. Gate AUC across eight feature views:

| view | dim | AUC | night AUC |
|---|---|---|---|
| full-frame mean *(best)* | 1536 | 0.8133 | 0.470 |
| base = current cached features | 1536 | 0.8108 | 0.495 |
| full grid2x2 | 3840 | 0.8074 | 0.465 |
| full rows4 | 3840 | 0.8060 | 0.482 |
| full bottom-half | 1536 | 0.8048 | 0.488 |
| square bottom-half | 1536 | 0.8024 | 0.492 |
| square rows4 | 3840 | 0.7986 | 0.487 |
| square grid2x2 | 3840 | 0.7893 | 0.468 |

**Every spatial variant is worse than plain mean pooling.** Clean-label AUC sits at
0.975-0.983 for all eight, i.e. the ceiling is set by labels, not by the view.
Feeding the full frame instead of the default 224x224 centre crop -- which
discards **31% of the frame width** -- is worth +0.0025 AUC. Real but negligible.

**HGB gate: AUC 0.768** against logistic's 0.813, night 0.426. Trees split on
individual dimensions and DINOv2 dimensions are not individually meaningful.
Consistent with the earlier regression sweep where HGB also lost to ridge.

Total movement from all of it: **0.811 -> 0.8195 AUC.** Feature engineering on the
frozen backbone is done. The remaining levers are the labels and the night gap.

**Hardware note:** the "re-embedding is expensive" premise is dead. Measured
2026-08-09 on the current machine (RTX 3050 6GB, torch cu126): **64 img/s, whole
corpus re-embeds in 1.5 min.** All eight views above cost ~5 minutes total.
Fine-tuning the backbone is now feasible *on compute*; the argument against it is
statistical -- 41 independent race groups, `wet` from 4 circuits and 28 shots.

### ~~FastAPI backend~~ — DONE 2026-08-08

`backend/`, see its README. Jobs-based async inference, lazy backbone, raw vs
temporal modes, plus ground-truth serving off `manifest.csv` / `labels_*.csv`.
37 endpoint tests pass.

**The full chain now runs end to end for the first time** — frames → DINOv2 →
Ridge → W → state machine → JSON. It had never been executed before, and it did
not work:

> **`predict.py` was broken on its default path.** `derive_temporal` returns a
> **dict**, but line 139 did `for c in t.columns`, which is an `AttributeError` on
> a dict. Anything not passing `--raw` crashed. Fixed. This is the same shape as
> every bug in §5 — the code looked right and had never been run.

Measured on the ARM laptop (CPU, x64 under emulation): backbone cold load ~27s,
embedding **0.17 s/frame**, so an 8-min video at 1 fps is ~80s. Comfortably
interactive, and much faster than the "minutes" the CPU-era notes assumed.

### ~~Frontend~~ — DONE 2026-08-08

`frontend/`, React + Vite, styled off the AI Race Month deck. Verified end to
end in a browser: 2019 German, 218 frames, MAE 0.176 against tyre-derived truth,
frame strip showing damp → drying → dry → wetting, and a tyre call.

Built for **hackathon problem statement 2 (Weather Whiplash)**. The brief's four
required outputs are all present: frames in, per-frame condition label, a trend
over time, and — new here — **a tyre-change call to action**, which nothing in
the pipeline produced before. That lives in `model/advice.py`, server-side, so
the UI and any CLI reading the same series cannot disagree about the track.

### Then
1. ~~**Audit the 2021 Belgian `wet` label**~~ — DONE 2026-08-09, §7.6. Label is
   correct; 25 non-track frames dropped; all published tables corrected.
2. Validate the state machine against real pit timings
3. Improve the W model — see above; the cheap levers are exhausted
4. **Apply the same audit to the other three `wet` races** — 2019 German, 2020
   Turkish and 2022 Monaco were never eyeballed frame by frame. They are
   OCR-aligned so their W is measured rather than assumed, but the "frame shows no
   road surface" defect is orthogonal to alignment and the shot filter is known to
   miss ~4% of it (§7.6).

---

## 7. Open problems — flagged, not solved

1. **No shot filter — now looked at, and it is real.** Replays are excluded, but
   broadcast also cuts to cockpit cams, garages, podium and crowd. Those get labelled
   with whatever the track was doing and are pure noise. Sampling 7 frames from
   `data/frames/2019_German_R/`: 2 were unusable — a **crowd shot** (`v000405000.jpg`,
   labelled `dry`, zero track visible) and a **pit-lane shot** (`v000300000.jpg`, also
   `dry`, and the pit surface reads darker than the track it is standing in for).
   Call it ~30% noise pending a bigger count. The other 5 were good trackside frames;
   `v000060000.jpg` is a textbook `drying` shot with the dry line forming.

2. ~~**Every frame carries the timing tower, and it may leak the label.**~~
   **FIXED — `CROP_LEFT_FRAC = 0.18` in `extract_frames.py`.** Kept here because the
   reasoning is worth not relearning. The tower occupied roughly the left **17%** of
   the stored 455×256 frame (x < ~77px) in both the 2019 and 2022 layouts.

   In 2019 the coloured bars beside each driver are **team** colours (HAM/BOT teal,
   VER blue, LEC/VET red) — no leak. **But the 2022+ layout adds a tyre-compound
   column at the tower's right edge**, and on 2022 Monaco lap 12 it reads `W` for the
   leading rows. `W_field` is computed from exactly those compounds, so a model that
   learns to read that column has learned to read its own labels off the picture.

   At 455px the glyph is ~2–3 pixels, dim, and clipped by the tower border, so the
   leak was plausible rather than proven — and not worth the effort of proving, since
   the same crop fixes the occlusion anyway. Frames are now **373×256**, still above
   the 224 the ViT crops to. `--crop-left 0` disables it; `probe()` never crops,
   because the lap counter a human navigates by lives in the discarded strip.

   The selftest asserts the output geometry. A crop that silently stops happening
   produces frames that look completely fine, which is the same failure shape as
   everything in §5.

   **Still uncropped:** bottom-edge graphics — sector-time strips, battle bars,
   sponsor banners. Smaller, less consistent, and they do not carry compound data,
   so they are noise rather than leakage. Left alone for now.
3. **W is very nearly trimodal, and the top of the range is nearly empty.**
   Re-measured over all **5,657** frames, 2026-08-09 (post-audit):

   | W | 0–.05 | .05–.2 | .2–.4 | .4–.6 | .6–.8 | .8–1.0 |
   |---|---|---|---|---|---|---|
   | frames | 2933 | 378 | 358 | **1756** | 75 | **182** |

   Two spikes, at 0 and at 0.5, and **4.5% of all mass above W=0.6** (was 3.3% on
   the old dataset — better, still tiny). The cause is
   the same herding as §7.6: tyre choice is a field-wide decision, so `W_field` sits
   at 0.0 (everyone on slicks), 0.5 (everyone on inters) or 1.0 (everyone on wets),
   and the intermediate values only exist during the crossover when the field is
   split. The "continuous 0–1 scale" of §1 is in practice mostly three values.

   This is awkward for a regressor: the informative part — the transitions, which is
   where `drying`/`wetting` actually live — is the sparse part, and the upper half of
   the output range has 147 frames total. Worth deciding deliberately whether to
   regress W, classify the three modes, or something in between, before training.

4. **The dataset is far smaller than its frame count — and the split must respect
   that.** **[block counts STALE — measured on 4,434 frames, not recomputed]**
   Grouping frames into *blocks* (same race, ≤2s between consecutive samples, i.e.
   one continuous run of broadcast) gives the real count of independent observations:

   | state | frames | blocks | frames/block |
   |---|---|---|---|
   | dry | 2416 | 1096 | 2.2 |
   | damp | 1311 | 53 | 24.7 |
   | wetting | 507 | 16 | 31.7 |
   | drying | 128 | 11 | 11.6 |
   | wet | 72 | 8 | 9.0 |

   4,434 frames → **1,170 blocks**. The flat races are genuinely independent (sampled
   10s apart, 1.0 frames/block); the aligned races are not (1s apart, **27.8 frames per
   block**). Everything that is not `dry` — 2,018 frames — is **88 observations**.

   Two consequences, both load-bearing:

   **(a) Never split train/val by frame.** A random split puts near-duplicates of the
   same broadcast second on both sides and returns a validation score that looks
   excellent and measures nothing. Split by *block* — finer than by race, so the 8
   `wet` blocks can be divided rather than sacrificed whole, and still leak-free.

   **(b) Reconsider fine-tuning.** §8 says "with CUDA, just fine-tune properly", which
   was reasoned from having a GPU. But the constraint was never compute — it is that
   the wet end of this dataset is ~88 independent observations, and a full ViT
   fine-tune has tens of millions of parameters to overfit them with. The GPU makes
   fine-tuning *possible*; the data does not make it *advisable*. `cache_features.py`'s
   frozen backbone plus a small head is arguably the correct architecture here on the
   merits, not merely the CPU-era compromise it was written as.

5. **W measures tyre choice, not water — and they come apart.** Found while
   investigating Suzuka 2022. Its opening laps are drenched enough to red-flag the
   race and put Sainz into a barrier, and they are labelled **W = 0.5, `damp`**,
   because `frac_inter = 1.0` — the whole field gambled on intermediates.

   The picture says flooded, the label says damp. This is not noise that averages
   out; it is biased by strategy, and it is part of why the model under-calls
   wetness. Distinct from the herding problem further down: that one is about the
   *slope* being too steep, this is about the *level* being wrong.

   There is no fix from inside the tyre-derived labelling. Worth knowing as a floor
   on how good any model can look, and an argument for external supervision — an
   RSCD-style dataset labels water directly rather than inferring it from strategy.

   Also settled: Suzuka's genuinely full-wet phase is the post-red-flag restart
   (session 193–205 min, W→1.00), and **that footage is not in the highlight** — the
   edit jumps from the opening laps straight to session 207 min. Nothing to recover.
   Do not spend time on it again.

6. **`wet` is thin, and half of it is assumed rather than measured.** ✅ **Audited
   2026-08-09 — the label is correct.** **157 frames from 4 races.**

   | race | wet frames | how labelled |
   |---|---|---|
   | **2021_Belgian_R** | **85 (54%)** | wholesale W=1.0, no alignment — **audited, holds** |
   | 2022_Monaco_R | 26 | OCR-aligned |
   | 2019_German_R | 24 | OCR-aligned |
   | 2020_Turkish_R | 22 | OCR-aligned |

   2021 Belgian ran two laps behind a safety car; the alignment pipeline correctly
   returned "no usable laps", and the whole file was assigned W=1.0 on the reasoning
   that everyone was on full wets. That was a bulk assumption, not a per-frame
   measurement, and it was 60% of the model's entire notion of W=1.0. Three checks:

   **(a) Is W=1.0 right? Yes, and it is externally corroborated.** FastF1 reports
   `Compound = UNKNOWN` for all 60 laps of the session, so no per-lap measurement was
   ever available — that part of the original note is confirmed, not a pipeline bug.
   But `session.race_control_messages` does carry the answer: at 18:07 local, before
   the restart, race control issued **`EXTREME TIRES MUST BE FITTED`** (*Extreme* is
   the regulation name for the full wet). That is a mandate on the entire field for
   the exact window the frames cover. The weather stream agrees (`Rainfall=True`,
   humidity 95–96%, track 14.5 °C), and the tyres visible in the frames are the
   deep-chevron full wet, not an intermediate. **W=1.0 is the best-supported label
   in the dataset, not the weakest.**

   **(b) Do the frames show the race? Mostly, but not all.** All 110 were reviewed by
   eye, shot by shot (30 shots). 25 of them contain no road surface anywhere:
   grandstand crowd in ponchos (12), the Red Bull garage (5), F1 logo bumpers and
   `LAP 2`/driver title cards (4), the FIA race control room (2), and two frames of
   featureless grey fog. For those, W=1.0 is a claim the pixels cannot support at any
   label quality, so they were dropped — 110 → 85. Per-frame verdicts and reasons are
   in `data/labels/audit_2021_Belgian_R.csv`; the frame files are still on disk with
   `W_smooth` blanked in the manifest, so `cache_features.py` reproduces the
   exclusion. No grid, podium or dry-track footage was found — the clip is entirely
   inside the wet window, so **nothing was mislabelled in the W dimension.**

   **(c) Did it change the results? Slightly, in the model's favour.** Headline MAE
   0.1720 → **0.1677**, R² 0.2922 → **0.3157**, `wet` MAE 0.570 → **0.539** with mean
   prediction 0.401 → **0.428** (n 182 → 157). The dropped frames were being predicted
   at 0.242 against the kept frames' 0.451, so they were dragging the wet row down.
   **Every conclusion survives**: still worse than a constant 0.5 on `wet`, still
   blind at the top of the range, and classify3 `high` recall went 7.8% → 6.8%.

   **What the audit did *not* fix:** the class is still only 4 circuits, so expect
   the model to learn "Spa in the rain" as much as "wet". And the shot filter was
   spot-checked against the manual verdicts here for the first time — it agreed on
   106/110 frames but kept an F1 logo bumper (`p_track=0.68`) and both race-control
   room frames (0.58, 0.71), while dropping one genuine foggy track shot (0.42). ~4%
   error, non-random and biased toward keeping graphics. The other three `wet` races
   have never had this treatment.

   `drying` is nearly as thin at 128 frames, though better spread — 6 races. Table
   in §6.
7. **No full race broadcasts exist in this dataset**, only highlights. So the full chain
   (ViT → state machine → correct state on continuous video) cannot be validated
   end-to-end. You can validate the state machine against tyre-derived W without video,
   and the ViT's W on held-out frames — but not the join. A workaround: order OCR-aligned
   frames into a pseudo-timeline. It's irregularly sampled, and `rolling_slope` currently
   assumes a fixed interval, so that needs work.
8. **The compound-signal cliff.** W falls 0.70→0.02 in ~10 min at Monaco and hits nearly
   the same steepness at Zandvoort (-0.0036 vs -0.0030 W/s). That's not the track drying
   at the same rate on two circuits — it's the pit lane emptying at the same rate. Herding
   compresses the transition; a fixed `PIT_LAG_S` shifts the curve but can't un-steepen it.
   The ViT would be trained to predict a cliff the pixels don't contain.
   **Deliberately deferred** until pit-timing validation gives something to measure
   against — don't tune it against a hunch. The fix would live in `temporal.py` and both
   paths inherit it.
9. **`damp` never commits as a state in some races** — `drying` is sticky and holds until
   `band == "dry"`. Working as designed, but worth knowing when reading state counts.

---

## 8. New machine setup

```bash
git clone <repo>            # or copy the folder WITHOUT .venv
cd weather-whiplash
python -m venv .venv
.venv/Scripts/activate      # Windows;  source .venv/bin/activate on Linux

# torch FIRST, explicitly — on Windows plain `pip install torch` gives the
# CPU-only wheel even with a CUDA GPU present
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

**Do not copy `.venv`.** Old machine was ARM running x64 Python under emulation
(`platform.machine()` said AMD64, processor was ARMv8 Qualcomm) with `torch 2.13.0+cpu`.

**What to move:**
- code + `data/labels/` — small, this is the valuable part
- `data/raw/` (9 GB) — or just re-run the gdown command above, probably faster
- `f1_cache/` — optional, regenerates automatically from FastF1

**Verify the move:**
```bash
python scripts/build_labels.py --selftest
python scripts/extract_frames.py --selftest
```
Both should print PASS.

### Training, now that there's a GPU
The CPU plan was: freeze the ViT backbone, cache embeddings once, fit a small head.
**With CUDA, just fine-tune properly** — the dataset is ~10k images at 256px, which is
minutes-per-epoch on any modern GPU. The frozen-feature approach stays a useful
fast baseline to compare against.

⚠️ **Superseded — see §7.4(b).** That advice reasoned from having a GPU. The binding
constraint was never compute: it is that the wet end of this dataset is a few dozen
independent observations, and a full ViT fine-tune has tens of millions of parameters
to overfit them with. **The frozen backbone plus a small head is the correct
architecture here on the merits**, not a CPU-era compromise. The `classify3` and
density-weighting results both point the same way — the ceiling is data, not capacity.

### Which machine is which

- The **ARM laptop** (Snapdragon X, x64 Python under emulation, no CUDA) produced
  commit `c1238c6`. `torch` there is CPU-only and always will be — do not follow the
  `--index-url .../cu124` line on that machine.
- The **GPU machine** (RTX 3050) produced everything from `1ac7cbf` on.

`requirements.txt` was missing `scikit-learn`, `joblib`, `easyocr` and
`huggingface_hub` for the entire GPU-machine period — the scripts that need them were
added without updating it, so a clean `pip install -r requirements.txt` produced an
environment that could not run `train_head.py` or `predict.py`. **Fixed 2026-08-08.**
