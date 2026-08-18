## What this changes

<!-- One or two sentences. If it fixes a bug, say what the wrong behaviour was. -->

## Checks

- [ ] `ruff check .` is clean
- [ ] `pytest backend/tests` passes
- [ ] `pytest backend/tests --runslow` passes — **required if this touches the
      model, the cache, or `inference.py`**; the fast suite cannot see inference bugs
- [ ] `cd frontend && npm run lint && npm run build`

## If it touches numbers

- [ ] Figures in docs were **re-derived from the files on disk**, not copied forward
- [ ] The unfiltered accuracy is still what the API reports (see `CONTRIBUTING.md`)

## If it touches data or publishing

- [ ] Nothing under `data/raw`, `data/frames` or `data/rscd_sample` is committed
- [ ] `push_to_space.py --dry-run` still shows the expected payload

## Notes for the reviewer

<!-- Anything you are unsure about, or a decision that could reasonably have
     gone the other way. -->
