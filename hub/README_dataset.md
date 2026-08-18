---
license: other
license_name: research-use-only
license_link: LICENSE
tags:
  - formula-1
  - motorsport
  - weather
  - road-surface
  - dinov2
  - embeddings
task_categories:
  - image-classification
  - tabular-regression
language:
  - en
pretty_name: Weather Whiplash — F1 Track Wetness
size_categories:
  - 1K<n<10K
---

# Weather Whiplash — F1 Track Wetness Dataset

Cached DINOv2 embeddings and tyre-derived wetness labels for detecting what an F1
track surface is doing from race video: `dry / damp / wet / drying / wetting`.

**This repository contains no video and no images** — only numeric embeddings and
derived label tables. See [Provenance and licensing](#provenance-and-licensing).

## The core idea

`drying` is a direction, not a look. A single frame of a damp track and a drying
track are the same picture — you only know it is drying by comparing against a
minute ago. So the system splits in two:

| part | job |
|---|---|
| image model | one frame → **W**, a wetness scalar in [0, 1] |
| state machine | W over time → `dry/damp/wet/drying/wetting`, via W's slope |

The image model never learns "drying". It only learns W. Every state is derived
downstream from the slope of W.

### Where the labels come from

No hand-labelling. The field's tyre choice *is* a continuous wetness estimate:

```
W_field(t) = (1.0*n_wet + 0.5*n_inter + 0.0*n_slick) / n_running
```

That is ~20 race engineers continuously estimating the surface, on the same 0–1
scale the model predicts. Retrieved from [FastF1](https://github.com/theOehrly/Fast-F1).
Its slope is the drying/wetting signal.

**Important caveat:** W measures *tyre choice*, not water. They come apart. The
opening laps of the 2022 Japanese GP were wet enough to red-flag the race, and are
labelled `W = 0.5, damp`, because the entire field gambled on intermediates. This
is not noise that averages out — it is biased by strategy, and it is a floor on
how good any model trained here can look.

## Contents

### `features/`

| file | shape | notes |
|---|---|---|
| `facebook__dinov2-base/features.npy` | (5657, 1536) float32 | **primary.** CLS token ‖ mean of patch tokens |
| `facebook__dinov2-base/index.csv` | 5657 rows | row-aligned to `features.npy` |

> **Not published: the `dinov2-small` cache.** It exists in the source repo —
> (4544, 768), from an older extraction — and it is deliberately kept *unfiltered*
> there, so it still contains the 25 frames the 2021 Belgian audit rejected for
> showing no road surface. It is not shipped here because publishing a second,
> smaller, pre-audit copy of the same corpus alongside the corrected one invites
> someone to train on the wrong one. The backbone comparison it supports is
> written up in the project's `CONTEXT.md` §6; the numbers survive, the stale
> vectors are not needed to read them.

Out-of-fold prediction tables, all race-grouped 5-fold:

| file | rows | what |
|---|---|---|
| `oof_predictions_unfiltered.csv` | 5657 | **the honest headline run** — every frame |
| `oof_predictions_filtered.csv` | 4991 | shot-filtered subset only |
| `oof_classify3_filtered.csv` | 4991 | 3-class low/mid/high variant |
| `shot_filter.csv` | 5657 | per-shot CLIP track-visibility scores |

> Every filename records whether the shot filter was applied, because the two are
> not comparable — scoring on the filtered subset is scoring on an easier subset.
> Use `oof_predictions_unfiltered.csv` for headlines.

### `labels/`

| file | count | what |
|---|---|---|
| `labels_<year>_<race>_R.csv` | 41 | per-5s tyre-derived W, slope, band, state, weather |
| `align_<year>_<race>_R.csv` | 18 | OCR lap-counter alignment, video time → session time |
| `race_survey.csv` | 1 | per-race W range; which races need alignment |

Key columns — `labels_*.csv`:
`session_time_s, n_running, frac_wet, frac_inter, frac_slick, W_field,
W_field_lagcorr, W_smooth, slope, band, state, Rainfall, TrackTemp, AirTemp, Humidity`

Key columns — `align_*.csv`:
`video_time_s, text, lap_read, countdown_s, is_replay, exact, session_time_s,
lap_kept, usable, W_smooth, state, band`

## Dataset statistics

**41 races, 5,657 frames** (dinov2-base). Frames are 373×256, with the left 18%
cropped to remove the broadcast timing tower — which in the 2022+ layout prints
the tyre compound the labels are derived from, and would otherwise let a model
read its own labels off the picture.

### Class balance

| state | frames | races |
|---|---|---|
| dry | 3113 | 37 |
| damp | 1661 | 16 |
| wetting | 598 | 9 |
| **wet** | **157** | **4** |
| **drying** | **128** | **6** |

### W is very nearly trimodal

| W | 0–.05 | .05–.2 | .2–.4 | .4–.6 | .6–.8 | .8–1.0 |
|---|---|---|---|---|---|---|
| frames | 2933 | 378 | 358 | 1756 | 75 | 157 |

Two spikes, at 0 and 0.5, and **4.1% of all mass above W=0.6.** Tyre choice is a
field-wide decision, so `W_field` sits at 0.0 (everyone on slicks), 0.5 (everyone
on inters) or 1.0 (everyone on wets); intermediate values exist only during the
crossover when the field is split. The "continuous 0–1 scale" is in practice
mostly three values, and the informative part — the transitions, where
`drying`/`wetting` live — is the sparse part.

### ⚠️ Known label risk: the `wet` class

`wet` frames by race:

| race | frames |
|---|---|
| 2021_Belgian_R | **85** |
| 2022_Monaco_R | 26 |
| 2019_German_R | 24 |
| 2020_Turkish_R | 22 |

**2021 Belgian contributes 54% of all `wet` frames, and it is the one race
labelled wholesale rather than by alignment.** The race ran two laps behind a
safety car, so the lap-alignment pipeline correctly returned "no usable laps",
and the whole file was assigned W=1.0 on the reasoning that everyone was on full
wets.

**Audited 2026-08-09 — the W=1.0 value is correct.** Two independent checks:
FastF1's own race control log for the session carries `EXTREME TIRES MUST BE
FITTED` before the restart (*Extreme* is the regulation name for the full wet),
and every tyre visible in the frames is the deep-chevron full wet, not an
intermediate. FastF1 reports `Compound = UNKNOWN` for all 60 laps, so no
per-frame measurement was ever possible for this session; the race control
mandate is the strongest evidence available and it says W=1.0.

**What the audit did change:** all 110 frames were reviewed by eye, shot by shot.
25 of them show no road surface at all — grandstand crowd, the Red Bull garage,
the FIA race control room, F1 logo bumpers and lap title cards — so `W=1.0` was a
claim their pixels could not support at any label quality. Those 25 were dropped
(110 → 85 frames). The per-shot verdicts and reasons are in
`labels/audit_2021_Belgian_R.csv`. The remaining caveat is unchanged and
structural: `wet` is still 4 circuits, so expect a model to learn "Spa in the
rain" as much as "wet".

## Splitting — read before you train

Grouping frames into *blocks* (same race, ≤2s between consecutive samples, i.e.
one continuous run of broadcast) gives the real count of independent
observations, and it is far below the frame count. The aligned races sample at
1s intervals, so consecutive frames are near-duplicates of the same broadcast
second.

**Never split train/val by frame.** A random split puts near-duplicates on both
sides and returns a validation score that looks excellent and measures nothing.
Measured: a naive random-frame split reports MAE 24% better than the truth from
identical features and head (0.1267 vs 0.1677, re-measured 2026-08-09).

Grouping is a ladder, not a binary — every step toward coarser grouping scores
worse, which is the shape of residual shared context:

| grouping | MAE | R² |
|---|---|---|
| shot (camera cuts) | 0.1671 | 0.366 |
| gap (sampling gaps) | 0.1754 | 0.308 |
| **race** | **0.1843** | **0.266** |

> ⚠️ **These three MAEs are historical** — measured on an earlier 4,544-frame
> version of this dataset and not recomputed on the current 5,657. The *ordering*
> is the finding, and it is structural rather than sample-specific, so it holds.
> Do not quote the absolute values.

**Group by race for any headline number.** It is the only one that answers what
deployment asks: can this read a session it has never seen? Use finer grouping
for lower-variance A/B comparisons during development, never for a reported
result.

## Loading

```python
import numpy as np, pandas as pd
from huggingface_hub import snapshot_download

d = snapshot_download(repo_id="<namespace>/<dataset-repo>", repo_type="dataset")

X   = np.load(f"{d}/features/facebook__dinov2-base/features.npy")   # (5657, 1536)
idx = pd.read_csv(f"{d}/features/facebook__dinov2-base/index.csv")  # row-aligned

y      = idx["W_smooth"].to_numpy()   # target
groups = idx["race"].to_numpy()       # ALWAYS group by this
```

## Provenance and licensing

Please read this before redistributing.

- **Embeddings** are derived from official Formula 1 race highlight videos, which
  are copyrighted by Formula One Management. This repository contains 1536-dim
  pooled vectors, not images, and frames cannot be reconstructed from them — but
  they are a derivative work.
- **Labels** are computed from timing and tyre-compound data retrieved via
  [FastF1](https://github.com/theOehrly/Fast-F1), which sources F1's live timing
  API. Underlying facts are not authored by this project.
- **Backbone**: embeddings were produced with
  [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) (Apache-2.0).
- **Deliberately excluded:** all RSCD-derived artifacts (`rscd_probe_feats.npz`,
  `rscd_probe.csv`), because the
  [RSCD dataset](https://thu-rsxd.com/rscd/) carries its own redistribution terms.
  The RSCD transfer experiment was evaluated and rejected (Spearman 0.22 — the
  domain gap between dashcam-at-3-metres and broadcast telephoto is real), so
  nothing of value is lost by their absence.
- **No video or image files are included in this repository.**

Released for **non-commercial research and educational use**. Not affiliated with,
endorsed by, or associated with Formula 1, the FIA, or any F1 team.

## Citation

```bibtex
@misc{weather_whiplash,
  title  = {Weather Whiplash: Tyre-Derived Track Wetness Estimation from F1 Broadcast Video},
  author = {Naman},
  year   = {2026},
  url    = {https://huggingface.co/datasets/<namespace>/<dataset-repo>}
}
```
