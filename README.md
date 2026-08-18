# Weather Whiplash

**Reads an F1 track surface from broadcast video and tells you when to change tyres.**

Feed it race footage. It scores every frame for wetness, watches how that score
moves, and calls the compound: `dry` · `damp` · `wet` · `drying` · `wetting`.

> AI Race Month · GrandPrix — Problem Statement 02, *Live track condition detector*.

---

## The idea in one paragraph

Track conditions flip faster than any weather report, and a team needs to know
*right now* whether the surface is getting safer or riskier. The obvious approach
is to classify each frame as dry, damp or wet. That approach cannot work, and
the reason is the whole project:

> **Drying is a direction, not a look.**
> A photo of a damp track and a photo of a drying track are *the same picture*.
> You only know it is drying by comparing against a minute ago.

So the system splits in two. The image model never learns "drying" — it learns
one number. The direction comes from watching that number move.

| part | job |
|---|---|
| **image model** | one frame → **W**, a wetness score from 0 to 1 |
| **state machine** | W over time → `dry/damp/wet/drying/wetting`, from W's *slope* |

---

## How it works

```
broadcast frame  →  crop timing tower  →  DINOv2-base  →  ridge head  →  W ∈ [0,1]
                                                                            │
                                              tyre call  ←  state machine  ←┘
```

**Input** — trackside or onboard video, sampled once a second. The left 18% of
every frame is cropped away: that is the broadcast timing tower, and in the 2022+
layout it prints the tyre compound. A model that learned to read that column
would have learned to read its own answer off the picture.

**AI (Hugging Face)** — [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)
embeds each frame (CLS token concatenated with the mean of the patch tokens,
1536-dim). A ridge head maps that to W. The backbone stays frozen: the wet end of
the training data is a few dozen independent observations, and a full fine-tune
has tens of millions of parameters to overfit them with.

**Output** — a condition label per frame, a trend graph, and a tyre recommendation.

### Nobody hand-labelled anything

This is the part worth stealing. There is no manually annotated dataset here.
The field's **tyre choice is already a continuous wetness estimate** — roughly
twenty race engineers judging the same surface, every lap, and betting a race on
being right:

```
W = (1.0 × n_wet + 0.5 × n_inter + 0.0 × n_slick) / n_running
```

Pulled straight from [FastF1](https://github.com/theOehrly/Fast-F1) timing data.
41 races, 5,657 labelled frames, zero human annotation. Its slope is the
drying/wetting signal.

**The honest caveat:** W measures *tyre choice*, not water. They come apart. The
opening laps of the 2022 Japanese GP were wet enough to red-flag the race and are
labelled `damp`, because the entire field gambled on intermediates.

---

## Running it

```bash
pip install -r requirements.txt

# terminal 1 — API
uvicorn backend.main:app --port 8000

# terminal 2 — UI
cd frontend && npm install && npm run dev
```

Open **http://localhost:5173** — use `localhost`, not `127.0.0.1`; Vite binds
IPv6 first on Windows.

Pick a race and hit **Analyse**. Every frame goes through the model; nothing is
pre-baked. Or upload your own video.

```bash
pytest backend/tests              # 19 tests, ~4s
pytest backend/tests --runslow    # +7 real-inference tests, ~40s
```

---

## How well does it work

Race-grouped 5-fold cross-validation, every frame scored out-of-fold, 5,657
frames across 41 races. **Grouped by race** because that is the only split that
answers the deployment question: can it read a session it has never seen?

| | |
|---|---|
| **MAE** | **0.168** |
| **R²** | 0.316 |
| baseline — always guess "dry" | 0.219 |

So: real signal, and a modest amount of it — about 23% better than guessing dry.

### Where it fails

| state | frames | MAE |
|---|---|---|
| dry | 3113 | 0.125 |
| damp | 1661 | 0.215 |
| wetting | 598 | 0.151 |
| drying | 128 | 0.222 |
| **wet** | **157** | **0.539** |

**It is effectively blind to heavy rain.** On `wet` frames it predicts 0.43
against a true 0.97 — worse than a constant 0.5 would be. Only four races in the
training set ran full wets, so the top of the range is nearly empty and the model
learned to hug the dense middle.

Reframing as classification does not fix it: a 3-class variant scores 70.4%
accuracy against a 58.3% majority baseline, but **6.8% recall on the wet class**.
The limit is the data, not the loss function.

Read it as: **reliable on dry, coin-flip on damp, blind to wet.** The app says
this on screen rather than hiding it.

---

## Layout

```
backend/     FastAPI inference API + 26 tests
frontend/    React + Vite UI
model/
  temporal.py    the state machine — W over time → condition
  advice.py      the tyre call
  w_head.joblib  trained ridge head
scripts/     data pipeline: labels, OCR alignment, extraction, training
data/labels/ tyre-derived ground truth, 41 races
CONTEXT.md   full engineering log — every decision, measurement and known bug
WHATS_LEFT.md open work
```

Two rules the codebase enforces:

**The state machine has exactly one implementation.** `model/temporal.py` is
called by both the label generator and the live pipeline, so when a prediction
disagrees with reality that is the model being wrong — not two copies of the
logic having drifted apart. `model/advice.py` sits beside it for the same reason:
the tyre call is computed server-side and never in the browser.

**Reported accuracy is the unfiltered figure.** The model bundle carries its own
`cv_mae` of 0.1692, measured on the shot-filtered subset it trained on. The API
publishes 0.1677 instead — the number for arbitrary frames. There is a test that
fails if that ever regresses.

---

## Hugging Face

- **Model used in the build:** [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) as the frozen vision backbone.
- **Published to the Hub:** the 5,657-frame embedding dataset with tyre-derived
  labels, and the trained W head, each with a full card documenting method,
  class imbalance and known label risks. `scripts/push_to_hub.py` builds and
  uploads both.

---

## Credits

Broadcast footage © Formula One Management, used here for non-commercial
research. Timing and tyre data via FastF1. Not affiliated with or endorsed by
Formula 1, the FIA, or any team.
