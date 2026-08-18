# Contributing

## Setup

```bash
pip install -r requirements.txt        # or requirements.lock for exact versions
cd frontend && npm ci
```

Two terminals to run it:

```bash
uvicorn backend.main:app --port 8000
cd frontend && npm run dev
```

Open **http://localhost:5173** — `localhost`, not `127.0.0.1`. Vite binds IPv6
first on Windows and `127.0.0.1` will simply refuse the connection.

## Before you push

```bash
ruff check .                      # must be clean
pytest backend/tests              # ~4s, no model download
cd frontend && npm run lint && npm run build
```

CI runs exactly these. The 7 tests marked `slow` need `facebook/dinov2-base`
(~330 MB) and are skipped by default — run `pytest backend/tests --runslow`
before anything that touches the model path, because the fast suite cannot see
inference bugs. One real one shipped that way: the embedding cache left a
variable unbound on a cache hit, and only the slow suite caught it.

## Four rules that are not style preferences

**1. Never reimplement the state machine.** `model/temporal.py` is imported by
both the label generator and the live pipeline so they run identical logic. If a
prediction disagrees with reality that is the model being wrong, not two copies
of the logic having drifted. `model/advice.py` sits beside it for the same
reason — the tyre call is computed server-side and never in the browser.

**2. Never commit anything under `data/raw`, `data/frames` or
`data/rscd_sample`.** These are F1 broadcast footage and a third-party academic
dataset. They are gitignored; if you find yourself adding `-f` to force them in,
stop. `scripts/push_to_space.py` and `scripts/push_private.py` enforce the same
split when publishing, and `push_private.py` cannot create a public repo by
design.

**3. Report the unfiltered accuracy.** The model bundle carries its own `cv_mae`
of 0.1692, measured on the shot-filtered subset it trained on. The API publishes
**0.1677** — the figure for arbitrary frames. There is a test that fails if that
regresses. Do not "fix" it by making the numbers match.

**4. Do not claim a trend the footage cannot support.** `rolling_slope` needs 45
consecutive seconds; the median F1 highlight shot is 1 second. Slopes are
computed per contiguous run and are simply absent across a cut. If you find
yourself filling those gaps, read `WHATS_LEFT.md` §1 first.

## Changing the feature cache

If you re-extract frames or add an audit, the cache under `data/features` goes
stale and `train_head.py` will refuse to run. Fix it in place:

```bash
python scripts/prune_audited.py --dry-run
python scripts/prune_audited.py
```

Prefer this to re-embedding. Dropping rows keeps the surviving vectors
bit-identical to the ones the published model was trained on; recomputing them
on different hardware does not — CPU and CUDA float paths differ in the last
bits, which is enough to move a published number.

## Documentation

`CONTEXT.md` is the engineering log: every decision, measurement and known bug,
with the reasoning. It is the most valuable file here. If you learn something
that would have saved you an hour, write it down there — including negative
results. Several sections exist only to stop someone re-running an experiment
that already failed.

Numbers in documentation must be re-derived from the files on disk before you
write them. Several have been wrong in this repo precisely because they were
copied forward from an earlier dataset.
