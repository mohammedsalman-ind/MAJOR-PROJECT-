# Changelog

Notable changes to this project. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

`CONTEXT.md` is the full engineering log — every decision and measurement,
including experiments that failed. This file is the summary.

## [Unreleased]

### Fixed

- **2021 Belgian advised slicks during a race abandoned for standing water.**
  The clip ends on five grandstand frames scoring `0.000`, which dragged
  smoothed W from 0.41 to 0.18 and manufactured a drying trend. Frames with no
  visible track are now excluded from the wetness series before any smoothing,
  slope or trend, and the tyre call reads the last *track-visible* frame rather
  than simply the last frame. Call is now `Damp and stable — intermediates`.
- **Slopes were computed across gaps in the footage.** `rolling_slope` builds
  its x-axis from `interval_s` alone and never reads the timestamps, so a hole
  was treated as one sample — 18 of 41 races have gaps, the largest 96 s against
  a 1 s median. The series is now split into contiguous runs at the same 2 s
  threshold `train_head` uses for blocks, and no slope is claimed across a break.
- **`recommend()` returned "No reading" whenever `state` was None**, which is
  exactly how a band-only call is requested. Silently broke the tyre call on
  every dry race.
- **The client used 0.25 as the damp threshold** while the state machine
  switched at 0.30, and printed 0.25 as fact. Thresholds are now served from
  `temporal.py` rather than mirrored.
- **The model repo shipped only the plain ridge head** while its card quoted the
  two-stage weather head's figures, so a downloader could not reproduce them.
- **The embedding cache left `imgs` unbound on a cache hit**, crashing video
  uploads. Caught only by the `--runslow` suite.
- **Three React widgets reset state inside an effect**, briefly rendering the
  previous race's data after a switch. Found by ESLint on its first run.

### Added

- **Runs without the frames directory.** `index.csv` is row-aligned to
  `features.npy` and carries every column the manifests did, so the gallery
  serves from cached embeddings — 218 frames in 0.33 s against 45 s, at
  identical MAE. This is what allows a public deployment that redistributes no
  F1 footage.
- **On-disk embedding cache**, keyed by content plus the preprocessing contract.
  Cold 45.2 s → warm 0.3 s on 2019 German, identical output.
- **Clip-level trend** (`temporal.clip_trend`) for footage too chopped to
  support a per-frame slope — the median highlight shot is 1 second against a
  45-second trend window.
- **Frame quality flags.** Crowd, garage and graphics frames are still scored
  but marked, with `mae_vs_truth_track_only` reported alongside the raw figure,
  never instead of it.
- **Job cancellation** (`POST /jobs/{id}/cancel`), cooperative at the next
  progress checkpoint. `DELETE` now cancels before forgetting, so it cannot
  orphan a running thread.
- **`scripts/prune_audited.py`** — drops audit-rejected rows from a feature
  cache in place, keeping surviving vectors bit-identical to the published ones.
- **`scripts/validate_pit_timing.py`** — held-out state transitions against real
  pit windows. Negative result, and an informative one: see `WHATS_LEFT.md` §1.
- **Deployment**: `Dockerfile`, `scripts/push_to_space.py` (allowlist-based),
  `scripts/push_private.py` (cannot create a public repo by construction).
- **Project infrastructure**: CI, ruff, ESLint, `pyproject.toml`,
  `requirements.lock`, `LICENSE`, and this file.

### Changed

- **Corpus is 5,657 frames, not 5,682.** The 2021 Belgian audit rejected 25
  frames showing no road surface. `wet` fell 182 → 157; headline MAE improved
  0.1720 → **0.1677**.
- `cache_features.py` now drops audit-rejected frames and defaults to
  `dinov2-base`, matching `train_head.py`. The two defaults previously
  disagreed, so a bare run of each produced numbers comparable to nothing.
- Three duplicate source videos removed (~717 MB), which explained the
  long-standing 44-videos-but-41-races gap.

### Removed

- `Explainer.jsx`, `Results.jsx`, `TrendChart.jsx` — superseded by the dashboard
  rebuild, imported by nothing (280 lines).
- `react-router-dom` — a dependency with no router behind it.

---

## [0.1.0] — 2026-08-09

First working end-to-end system.

### Added

- Frozen `facebook/dinov2-base` + ridge head predicting **W**, a wetness scalar,
  from a single broadcast frame.
- `model/temporal.py`, the shared state machine turning W over time into
  `dry / damp / wet / drying / wetting`. Imported by both the label generator and
  the live pipeline so they cannot drift.
- Tyre-derived labels from FastF1 — 41 races, zero human annotation.
- OCR lap-counter alignment mapping video time to session time.
- FastAPI backend with job-based async inference; React + Vite dashboard.
- Two-stage weather-aware head (MAE 0.1227 vs 0.1677) for races with a known
  session.
- Frame-by-frame audit of all four wet races.
- Published dataset and model to the Hugging Face Hub.

### Known limitations

- **Effectively blind to heavy rain**: MAE 0.539 on `wet`, predicting 0.43
  against a true 0.97. Only four races ran full wets.
- The join between the image model and the state machine is **untested**, not
  tested-and-good. Validating it needs continuous footage, which this corpus
  does not contain.
