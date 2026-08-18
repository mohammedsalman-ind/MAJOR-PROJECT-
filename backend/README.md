# Backend — inference API

FastAPI service wrapping the trained W head and the shared state machine.

```bash
uvicorn backend.main:app --reload
```

Interactive docs at `http://127.0.0.1:8000/docs`.

## What it does

```
video / frames  →  decode  →  DINOv2-base  →  Ridge  →  W ∈ [0,1]  →  temporal.py  →  state
                   373×256     (n, 1536)              per frame        (optional)
```

Inference only. It does not train, does not touch FastF1, and reads `data/labels/`
only to serve ground truth for comparison.

**250 MB in, ~80 KB out.** Everything expensive is transient — decoded frames and
embeddings live for the job's lifetime and are then discarded.

## Endpoints

| method | path | notes |
|---|---|---|
| `GET` | `/health` | `ok` / `degraded` + whether the backbone is up |
| `GET` | `/model` | metadata, honest metrics, measured limitations |
| `POST` | `/predict/video` | upload → `202` + `job_id` |
| `POST` | `/predict/frames/{tag}` | score an extracted race → `job_id` |
| `GET` | `/jobs/{id}` | state, stage, percent |
| `GET` | `/jobs/{id}/result` | `409` until done, then the payload |
| `POST` | `/jobs/{id}/cancel` | `202` — cooperative, lands within one batch |
| `DELETE` | `/jobs/{id}` | cancels if running, then forgets it |
| `GET` | `/races` | extracted races and what truth they carry |
| `GET` | `/races/{tag}/truth` | ground-truth series (`?source=manifest\|labels`) |
| `GET` | `/races/{tag}/weather` | FastF1 session weather: rain, track/air temp, humidity |
| `GET` | `/races/{tag}/tyres` | compounds the field actually ran (history, not a recommendation) |

## Three design decisions worth knowing

**1. `mode` defaults to `raw`, and raw OMITS the temporal fields.**

On edited highlights the timeline is a fiction — video minute 3 might be lap 8 and
minute 4 lap 40 — so slope, and therefore every `drying`/`wetting` call, is
meaningless. Almost all F1 footage that exists is highlights, so opting *in* to
`temporal` is the safe default. The fields are absent rather than null, because a
null invites a client to render a gap where there is no meaning at all.

**2. The backbone loads lazily; the bundle loads eagerly.**

The bundle is 43 KB sitting next to the code — if it is missing, that is a
deployment error and `/health` says so. The backbone is ~330 MB from the HF cache,
so it loads on first inference. A machine without it cached still boots and serves
`/model`, `/races` and `/health` as `degraded` instead of crash-looping.

**3. `/model` does not report `bundle["cv_mae"]`.**

That figure is 0.1692, measured on the shot-filtered subset the head trained on
(`shot_filtered: True`, `n_train: 4991`) — an easier problem than arbitrary
broadcast frames. The API reports the unfiltered **0.1677 / R² 0.3157**, verified
race-grouped over 5,657 frames. See `backend/config.py:PERFORMANCE`.

## Reuse, not reimplementation

`services/inference.py` calls `model.temporal.derive_temporal` and the decode/embed
helpers in `scripts/predict.py`. The state machine especially must never be
reimplemented — the point of `temporal.py` is that the label pipeline and the live
pipeline run identical code, so a disagreement is the model being wrong rather than
two drifted copies.

One change was needed to make that reuse safe: `embed_images` now accepts a
preloaded `proc`/`model`. It previously loaded ~330 MB on every call, which is fine
for a one-shot CLI and fatal for a server. The CLI still works unchanged.

## Measured performance

On this machine (CPU, x64 under ARM emulation):

| | |
|---|---|
| backbone cold load | ~27 s |
| embedding | **0.17 s/frame** |
| 8-min video @ 1 fps (~480 frames) | ~80 s embed + decode |
| 71 MB video @ 10 s interval | 18.6 s total |

Jobs run on a **single-worker** executor. Two concurrent torch jobs on one CPU do
not go twice as fast — they thrash cache and double peak memory (~137 MB of decoded
frames per 8-minute clip). They queue instead.

## Tests

```bash
pytest backend/tests              # 19 tests, ~4s, no backbone needed
pytest backend/tests --runslow    # +7 real-inference tests, ~40s
```

The split is deliberate: the backbone is genuinely absent on some machines (it
was not cached on the ARM laptop), and a suite that cannot run on the dev machine
is a suite nobody runs. Slow tests are *skipped* rather than merely marked,
because pytest runs marked tests by default.

Two of them are worth knowing about:

- `test_model_reports_unfiltered_metric` guards the trap this project actually
  fell into — publishing the bundle's flattering filtered `cv_mae`.
- `test_derive_temporal_returns_dict_not_dataframe` pins the contract that broke
  `predict.py`, which raised `AttributeError` on its default path because nobody
  had ever run it.

## Cancellation

Cooperative, not preemptive — a torch forward pass cannot be interrupted from
outside. The progress callback doubles as the checkpoint, so a cancel lands
within one embedding batch rather than after the whole video.

Deleting a running job cancels it first. The worker closure keeps its own
reference to the job, so the flag is still observed after the store has forgotten
it — otherwise `DELETE` would orphan a thread that runs to completion burning CPU
for a result nobody will read.

## Configuration

All optional, all via environment:

| var | default |
|---|---|
| `WW_MODEL` | `model/w_head.joblib` |
| `WW_DEVICE` | `auto` (`cuda` if available) |
| `WW_INTERVAL` | `1.0` |
| `WW_BATCH_SIZE` | `32` |
| `WW_MAX_UPLOAD_MB` | `600` |
| `WW_JOB_TTL` | `3600` |
| `WW_CORS` | `http://localhost:3000,http://localhost:5173` |

## Known limits

- Jobs are in-memory: restarting drops history. Correct durability for results that
  are cheap to recompute; swap for Redis when there is a second user.
- No embedding cache. Re-analysing the same video pays the full DINOv2 cost again.
  Keying a cache on file hash is the single biggest available speedup if you plan
  to demo the same clip repeatedly.
- `derive_temporal` assumes a **fixed** sampling interval (`rolling_slope` does).
  The API fixes the interval per job. Irregularly sampled input produces wrong
  slopes — a known gap, see CONTEXT.md §7.7.
- No auth, no rate limiting. Local single-user service.
- **The model is effectively blind to `wet`.** MAE 0.539 on that class, predicting
  0.428 against a true 0.967. `GET /model` returns the full list.
