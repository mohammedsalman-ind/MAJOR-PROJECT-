---
license: other
license_name: research-use-only
tags:
  - formula-1
  - motorsport
  - weather
  - road-surface
  - dinov2
  - ridge-regression
pipeline_tag: image-feature-extraction
library_name: sklearn
---

# Weather Whiplash — W head

A linear regression head over frozen [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)
features that predicts **W**, a track-wetness scalar in [0, 1], from a single
frame of F1 broadcast video. Ships with the temporal state machine that turns a
W series into `dry / damp / wet / drying / wetting`.

> **Read the [Limitations](#limitations--read-this) section before using this.**
> The model is a working baseline with real but modest signal, and it is
> effectively **blind to the `wet` end of its own output range.**

## What's in here

| file | what |
|---|---|
| `w_head.joblib` | Ridge regressor + preprocessing contract, as a bundle |
| `w_head_weather.joblib` | optional two-stage head, **better but not always usable** |
| `temporal.py` | the state machine: W over time → track state |
| `advice.py` | the tyre call, derived from state and slope |

### Two heads, and when each one applies

`w_head.joblib` is the one that always works: one frame in, one wetness score
out. It is what an uploaded clip gets, because a clip has no session and
therefore no weather.

`w_head_weather.joblib` gates on "is there water at all", then runs a wetness
head fitted only on wet frames, with session weather as an extra input. It is
**materially better** — MAE 0.1227 against 0.1677, R² 0.366 against 0.316,
nested out-of-fold and race-grouped — but it needs `Rainfall`, `TrackTemp` and
`Humidity` for the session, so it can only serve a race whose session is known.

Two of its reported figures read stronger than they are, so take them precisely:

- **`high_w_recall` 0.706** counts a genuinely wet frame as a hit once the model
  scores it **0.4**, which is the *damp* band. It says the model noticed water,
  not that it graded it. `wet_mae` of 0.531 in the same bundle is what grading
  looks like.
- **`dry_fpr` 0.043** is dry frames scored at or above the damp threshold — dry
  called *damp or wetter*, not "called wet".

The bundle carries its own preprocessing parameters (`crop_left_frac`,
`short_side`, `backbone`, `feature_dim`) rather than relying on hardcoded values,
so a retrained head with different settings still runs correctly.

```
head ridge   alpha 1000.0   backbone facebook/dinov2-base   feature_dim 1536
grouping race   n_races 41   n_train 4991   shot_filtered True
cv_mae 0.1692   cv_r2 0.3226   crop_left_frac 0.18   short_side 256
```

## Architecture

```
frame → crop left 18% → resize short side 256 → dinov2-base
      → CLS ‖ mean(patch tokens)  (1536-dim)
      → StandardScaler → Ridge → W ∈ [0,1]
      → derive_temporal()  → dry/damp/wet/drying/wetting
```

**The head is linear on purpose.** Gradient boosting was tried and lost on every
backbone and weighting combination — consistent with a small *effective* sample
size, where extra capacity has nothing to feed on. The frozen backbone is also
deliberate: the wet end of the training data is a few dozen independent
observations, and a full ViT fine-tune has tens of millions of parameters to
overfit them with.

**The left-18% crop is not cosmetic.** The broadcast timing tower occludes a
sixth of every frame, and in the 2022+ layout it prints the tyre compound the
labels are derived from. A model that learned to read that column would have
learned to read its own labels off the picture.

## Performance

**Read the two columns carefully — they are not interchangeable.**

This bundle was trained on the **shot-filtered** subset (`shot_filtered: True`,
`n_train: 4991`), and the `cv_mae` stored inside it was measured on that same
subset. Frames the CLIP shot filter drops are crowd shots, garages and podium
cutaways — frames with little or no visible track. Scoring only on what survives
the filter is scoring on an easier problem.

Race-grouped 5-fold, every frame scored out-of-fold, 41 races:

| | **this bundle** (shot-filtered) | all frames (unfiltered) |
|---|---|---|
| n frames | 4,991 | **5,657** |
| MAE | 0.1692 | **0.1677** |
| R² | 0.3226 | **0.3157** |
| baseline: predict the mean | 0.2465 | 0.2408 |
| baseline: predict zero | 0.2317 | 0.2186 |

**Quote 0.1677 as the headline.** It is what the model scores on arbitrary
broadcast frames, which is what deployment actually hands it. The 0.1692 in
`bundle["cv_mae"]` is the filtered figure and is mildly optimistic; it is retained
in the bundle for provenance, not as an accuracy claim.

Either way there is real signal, and it is modest — about **23% better than always
guessing zero**.

The per-state table below is computed on all 5,657 frames.

### Per-state — where it breaks

| state | n | MAE | mean pred | mean true |
|---|---|---|---|---|
| dry | 3113 | 0.125 | 0.130 | 0.009 |
| damp | 1661 | 0.215 | 0.320 | 0.499 |
| wetting | 598 | 0.151 | 0.254 | 0.278 |
| drying | 128 | 0.222 | 0.315 | 0.474 |
| **wet** | **157** | **0.539** | **0.428** | **0.967** |

**The model has collapsed toward the middle and never predicts the top of the
range.** On `wet` frames it predicts 0.428 against a true 0.967 — *worse than a
constant 0.5 would be*. With 4.1% of label mass above W=0.6, hugging the dense
region is the error-minimising strategy, and the optimiser found it.

Read it as: **reliably says "dry", coin-flip on "damp", blind to "wet".** For a
system whose purpose is catching weather transitions, the working part is the
part that was least needed.

### 3-class variant

An alternative logistic head on low/mid/high bins (`W<0.3 / 0.3–0.7 / ≥0.7`,
the state machine's own thresholds), n=4,991:

| metric | value |
|---|---|
| accuracy | 0.7039 |
| majority-class baseline | 0.5832 |
| low recall | 0.819 |
| mid recall | 0.583 |
| **high recall** | **0.068** |
| W reconstructed from class probabilities, MAE | 0.1977 |

Reframing as classification **does not fix the wet problem** — high recall is
6.8%. The limit is the data, not the loss shape. This is corroborated by a
separate result: density-weighting the regression loss moved wet predictions up
as designed, but left *balanced* MAE unchanged (0.2753 → 0.2734, against a ±0.019
fold spread). It buys the wet end by selling the dry end at roughly 1:1.

**`w_head.joblib` contains the Ridge regressor, not this classifier.**

## Usage

```python
import joblib, numpy as np, pandas as pd
from huggingface_hub import hf_hub_download

bundle = joblib.load(hf_hub_download("<namespace>/<model-repo>", "w_head.joblib"))
print(bundle["backbone"], bundle["crop_left_frac"], bundle["short_side"])

# X: (n, 1536) dinov2-base features, CLS concatenated with mean patch tokens,
#    from frames preprocessed with the bundle's own crop/resize values.
W = np.clip(bundle["model"].predict(X), 0.0, 1.0)
```

Turning W into track state:

```python
from temporal import derive_temporal

# times_s must be real elapsed seconds; interval_s is the sampling period
states = derive_temporal(pd.Series(W), pd.Series(times_s), interval_s=1.0)
print(states["state"].value_counts())
```

`derive_temporal` owns the ordering — smooth, *then* slope, *then* band off the
smoothed series. Call it rather than the primitives; the order is part of the
contract and is the thing most likely to be subtly wrong in a reimplementation.

## Limitations — read this

1. **Blind to `wet`.** See the table above. MAE 0.539 on the class that matters
   most, and it under-predicts by 0.54 W on average there.
2. **The `wet` training data is thin, and half of it is assumed.** 157 frames
   from 4 races, and 54% of them come from a single race (2021 Belgian) that was
   labelled wholesale rather than per-frame. The model's entire notion of W=1.0
   rests on that. Audited 2026-08-09: the W=1.0 value is corroborated by FastF1's
   race control log (`EXTREME TIRES MUST BE FITTED`) and by the tyres visible in
   the frames, and 25 frames showing no road surface were dropped. The value is
   right; the *diversity* is still 4 circuits.
3. **Labels measure tyre choice, not water.** Where the field gambles on the
   wrong compound, the label is wrong in a biased, non-averaging way.
4. **State output is meaningless on edited footage.** Highlights are cuts —
   video minute 3 might be lap 8 and minute 4 lap 40. The slope, and therefore
   every `drying`/`wetting` call, is fiction on such a file. Use W only there.
   State output is trustworthy on continuous broadcast.
5. **Never validated end to end.** The training corpus is highlights only, so the
   full chain (frame → W → state → correct state on continuous video) has never
   been checked against a real race. The two halves are validated separately; the
   join is not.
6. **Trained on 2018–2025 F1 broadcast footage** at 26+ circuits. Behaviour on
   other series, other camera systems, or non-broadcast video is untested.
7. **`bundle["cv_mae"]` understates error.** It is 0.1692, measured on the
   shot-filtered subset the model was trained on; on all frames the figure is
   0.1677. Any UI that surfaces the bundle's own number is quoting the optimistic
   one.

## Intended use

Research and educational use: studying weakly-supervised labelling from
strategy signals, temporal state derivation from a scalar, and domain limits of
frozen ViT features on broadcast video.

**Not intended for** race strategy decisions, betting, safety-critical judgement,
or any application where a wrong `wet` call carries a cost. It gets `wet` wrong
almost every time.

Not affiliated with, endorsed by, or associated with Formula 1, the FIA, or any
F1 team.

## Training data

See the companion dataset repository. 41 races, 5,657 frames, labels derived from
FastF1 tyre-compound data.
