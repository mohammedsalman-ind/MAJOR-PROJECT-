# Frontend — live track condition

React + Vite. Dark F1 broadcast styling taken from the AI Race Month deck.

```bash
# terminal 1 — API
uvicorn backend.main:app --port 8000

# terminal 2 — UI
cd frontend && npm install && npm run dev
```

Then open **http://localhost:5173**.

> Vite binds IPv6 first on Windows, so use `localhost`, not `127.0.0.1`.

The API is reached through a `/api` proxy declared in `vite.config.js`, so the
browser never makes a cross-origin request in dev, and the built bundle can be
served from the same origin as FastAPI without changing a single URL.

## What it does

| | |
|---|---|
| **Explainer** | why this is not plain image classification, the `INPUT › AI › OUTPUT` flow, and where the labels come from |
| **Race picker** | 41 pre-analysed races; the five with interesting weather are surfaced first |
| **Upload** | any video file, analysed in raw mode |
| **Condition readout** | state, W, and trend direction |
| **Tyre call** | the recommendation, colour-coded by urgency |
| **Trend chart** | W over time, prediction against tyre-derived truth, scrub to inspect |
| **Frame strip** | real thumbnails with per-frame labels |
| **Honesty panel** | measured accuracy, including where the model is weak |

## Three design decisions

**Red is reserved for action.** The deck uses one accent, so track states get
their own ramp — cyan `wet`, amber `damp`/`drying`/`wetting`, green `dry`. If
`WET` were also red it would compete with the tyre call, and the one thing the
user must act on would stop being the loudest thing on screen.

**Uploads default to raw mode.** Almost every F1 video anyone has to hand is an
edited highlight, where minute 3 might be lap 8 and minute 4 lap 40. The slope
is fiction on such a file, so no trend and no tyre call are claimed — the UI
says so rather than rendering a confident wrong answer. Pre-extracted races run
in temporal mode because their frames carry real aligned timestamps.

**The honesty panel is prominent, not buried.** It reports `MAE 0.539 on wet —
weak` directly beneath the model's own output. The brief names clarity as the
deciding factor, and a judge who asks "how good is it?" should find the answer
already on screen.

## Where logic is *not*

The tyre recommendation is computed in **`model/advice.py`**, server-side, not
in JavaScript. Same reasoning as `model/temporal.py`: the moment two
implementations of "what is the track doing" exist, they can disagree and
there is no way to tell which is wrong. The frontend renders a decision; it
never makes one.

Likewise the trend arrow reads the `slope` the state machine already produced
rather than recomputing a gradient from the plotted points.

## Files

```
src/
  api.js                 fetch wrapper + job polling
  App.jsx                shell, controls, job orchestration
  styles.css             design tokens
  components/
    Explainer.jsx        the "what/why/how" section
    Results.jsx          hero, tyre call, chart, strip, caveats
    TrendChart.jsx       hand-rolled SVG — two polylines, three bands
    Honesty.jsx          measured limits
```

`TrendChart` is hand-rolled rather than pulling in a chart library: it is two
polylines and three shaded bands, and the dependency would cost more than it
saves.
