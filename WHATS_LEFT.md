# What's left

Open work, most valuable first. Nothing here blocks a submission — the pipeline
runs end to end and the hackathon brief's four deliverables are all present.
These are the things that would make it *better* or *more trustworthy*.

Numbers verified against the files on disk on **2026-08-09**, after the 2021
Belgian audit. See `CONTEXT.md` for the full engineering log.

> **If you read one thing here, read §1.** The pit-timing validation has now been
> run. It could not confirm the state machine, because F1 highlights cut once a
> second and the trend window is 45 seconds — and finding that out fixed three
> live bugs, including one that advised slicks during a race abandoned for
> standing water.

### Recently closed

- ~~**Audit the 2021 Belgian `wet` label.**~~ All four wet races audited frame by
  frame (`data/labels/audit_*.csv`); 25 of 110 Belgian frames dropped — crowd in
  ponchos, garage interiors, race control, title cards, featureless fog. Corpus
  5,682 → **5,657**, `wet` 182 → **157**, headline MAE 0.1720 → **0.1677**.
  Worth noting: the CLIP shot filter had already flagged 22 of those 25, agreeing
  with a careful human pass on 106 of 110 frames — better than §6's "barely
  matters" verdict suggested. It is a poor *training-set* filter and a good
  *junk detector*, which is not the same claim.
- ~~**Use the weather data.**~~ Done, and further than planned:
  `/races/{tag}/weather` and `/races/{tag}/tyres` serve it, and
  `model/w_head_weather.joblib` is a weather-augmented two-stage head with a test
  asserting it beats the base head.
- ~~**Duplicate source videos.**~~ ~717 MB deleted; `data/raw/` is 41 files, one
  per race. This also explained the long-standing 44-videos-but-41-races gap.
- ~~**Belgian's displayed accuracy.**~~ `mae_vs_truth_track_only` is reported
  **alongside** `mae_vs_truth`, never instead of it. On 2021 Belgian that is
  0.384 against 0.472. It does not always flatter: 2023 Dutch is 0.0831
  track-only against 0.0822 overall, because a mostly-dry race's junk frames were
  easy points.
- ~~**Slopes computed across sampling gaps.**~~ `rolling_slope` builds its x-axis
  from `interval_s` alone and never reads the timestamps, so a gap was treated as
  a single step — **18 of 41 races have gaps, the largest 96 s against a 1 s
  median.** The API now splits into contiguous runs at the same 2 s threshold
  `train_head` uses for blocks, and claims no slope across a break.
- ~~**No embedding cache.**~~ Added, keyed on content plus the preprocessing
  contract. Cold 45.2 s → warm 0.3 s on 2019 German, **149×**, identical output.
- ~~**Stale feature cache.**~~ `scripts/prune_audited.py` drops audit-rejected
  rows in place — seconds, no GPU, and it keeps the surviving vectors
  bit-identical to the ones the published model was trained on.

---

## 1. Validate the state machine against real pit timings — RUN, and the answer is "not on this footage"

Open since the first commit. `scripts/validate_pit_timing.py` now runs it. The
result is **negative, and it is the most useful thing this project has measured
about its own limits.**

### How the circularity was avoided

The obvious version of this test *is* circular: W is computed from compound
share, so comparing label-derived states against compound changes compares W
with itself.

The script uses **`W_pred_oof`** instead — the out-of-fold prediction, where each
frame was scored by a model fitted on other races only. That model never saw the
race's footage and never saw its compounds. It read pixels. Comparing that
against real pit timing is a genuine end-to-end test of image → W → slope →
state.

Residual caveat, stated in the script: the training *target* was
compound-derived, so agreement means "it reads wetness off pixels well enough to
anticipate a held-out race's strategy", not "it discovered strategy
independently".

### The result

```
comparable events: 4 of 16      model called it first: 3/4
median lead: 416s               events the model never called: 8
```

**Do not quote the 3-of-4.** n=4 is not a finding. The finding is *why* only four
were comparable:

```
rolling_slope needs 45 consecutive samples at 1s
unbroken runs in this footage: median 15, longest 107
runs long enough for one slope: 14 of 79  (17.7%)
camera shots >= 45s across the whole corpus: 8 of 1,590  (0.5%)
```

**F1 highlights cut roughly once a second; the trend window is 45 seconds.** On
edited footage the state machine can almost never commit to a direction, so there
is nothing to compare against a pit stop. That is a property of the FOOTAGE, not
of the model — and it confirms quantitatively what `predict.py` has asserted
since commit one: *"on an EDITED highlight the timeline is fiction."*

### What it changed

The run exposed three live bugs, all fixed and covered by regression tests:

1. **2021 Belgian advised slicks in a downpour.** Its clip ends on five
   grandstand frames scoring 0.000, which dragged smoothed W from 0.41 to 0.18
   and manufactured a drying trend. Frames with no track surface are now excluded
   from the wetness series before any smoothing, slope or trend — and `latest()`
   reads the last *track-visible* frame, not simply the last frame.
2. **`recommend()` returned "No reading" whenever `state` was None**, which is
   exactly how a band-only call is requested. It silently broke the tyre call on
   every dry race.
3. **The embedding cache left `imgs` unbound on a hit**, crashing video uploads.
   Only the `--runslow` suite caught it.

It also motivated `clip_trend()` — direction across a whole clip rather than an
instantaneous slope, which is the strongest claim edited footage supports, and
what now makes two of the brief's four required outputs honest rather than
fictional.

### What is still open

**Validating the join needs continuous footage, which this corpus does not
contain.** A full race broadcast — not a highlights edit — would give the 45
consecutive seconds the trend window needs, and the script would run as
originally intended. Until then the join is **untested rather than
tested-and-good, and should be described that way.**

The genuinely non-circular refinement also remains: compare against something W
was never built from — lap-time deltas, or the `Rainfall` flag on
`/races/{tag}/weather`.

---

## 2. Improve the W model — the cheap levers are exhausted

Three independent attempts to fix the wet blindness have now failed the same way:

| attempt | result |
|---|---|
| density-weighted regression loss | moved wet predictions up, but *balanced* MAE unchanged (0.2753 → 0.2734, fold spread ±0.019). Buys the wet end by selling the dry end, roughly 1:1 |
| 3-class classification (`--mode classify3`) | 70.4% accuracy vs 58.3% majority baseline, but **6.8% recall on `high`**, and reconstructed-W MAE 0.1977 — *worse* than the regressor's 0.1677 |
| removing the 25 mislabelled `wet` frames | helped, but modestly: `wet` MAE 0.570 → **0.539**. The class is cleaner, not bigger |

Gradient boosting also lost to plain ridge on every backbone and weighting
combination, which is what a small *effective* sample size looks like.

**The ceiling is the data, not the objective, the head, or the capacity.** The
audit confirmed it from the other direction — cleaning the labels improved
things, but 157 wet frames across 4 circuits is still only 4.1% of the corpus
above W=0.6. Remaining paths are all data-side:

- **More wet footage.** The direct fix and the only one likely to move the
  number. 2023 Brazil qualifying, 2024 São Paulo, 2007/2011 Canada.
- **Finer sampling in the rare states.** `drying` is 128 frames across 6 races.
  Extraction rate is a CLI flag and re-running flat races is pure video decode.
- **Frame-sequence input.** Feed a short window of consecutive frames rather than
  one, so the head sees motion — spray, standing water, a visible dry line. The
  one genuinely untried architectural idea.

---

## 3. Smaller things

- **The HF dataset repo predates the audit.** Re-run `scripts/push_to_hub.py`
  against the *current* 5,657-frame artifacts. The card is already correct; the
  data is not.
- **48 MB of `.npy` remains in git history.** `data/features/` is untracked now,
  but removing it from history needs `filter-repo` and a force push. **Do not do
  this** on `main` or a live branch — park it until everyone has pushed.
- **`derive_temporal` assumes a fixed sampling interval** (`rolling_slope` does).
  The API splits into contiguous runs so the assumption is true where it is
  applied, rather than assumed and violated. Irregular input within a run would
  still produce wrong slopes.
- **`data/features/facebook__dinov2-small/` is deliberately unfiltered** and
  still holds the 25 audited-out frames. Intentional — filtering breaks the
  historical backbone comparison it exists for, and it cannot be regenerated
  because the 4,544-frame extraction predates the current frame set.
  `train_head.py` guards against training on it, and `push_to_hub.py` does not
  publish it. See its `STALE.md`.
