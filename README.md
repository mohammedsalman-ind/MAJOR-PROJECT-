# Weather Whiplash

**Reads F1 track wetness from broadcast video and tells you when to change tyres.**

Every frame is scored **W ∈ [0, 1]** (0 = bone dry, 1 = standing water). The *direction* that score moves drives the tyre call — a drying track and a damp track look identical in a photo; only the slope over time tells you which is which.

> **Honest caveat:** The model is effectively blind to heavy rain — MAE 0.539 on `wet` frames. Only four races in the training set ran full wets. The app reports this on screen.

---

## Features

- **Live video analysis** — drop in any F1 broadcast clip; scores every frame in memory
- **Race gallery** — 41 pre-scored races with tyre-derived ground truth
- **Weather overlay** — FastF1 session weather (track/air temp, humidity, rainfall)
- **Tyre analysis** — compound choices per circuit, wet/slick split
- **Track map widget** — circuit SVG per race
- **REST API** — documented at `/docs`

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | React 18 + Vite + Tailwind CSS v4 |
| Backend | FastAPI + Uvicorn |
| ML backbone | `facebook/dinov2-base` (frozen, ~330 MB, loaded from HF cache) |
| ML head | Ridge regression (`scikit-learn`), bundled as `model/w_head.joblib` |
| Temporal model | Custom state machine in `model/temporal.py` |
| Video decode | PyAV |
| Data | FastF1 timing, 41 races, 5,657 labelled frames |
| Deployment | Docker (HF Spaces / Render) + Vercel (frontend) |

---

## Project Structure

```
weather-whiplash/
│
├── backend/                  # FastAPI inference API
│   ├── routers/              # health, predict, races endpoints
│   ├── services/             # model registry, inference, dataset, jobs
│   ├── tests/                # pytest test suite (38 fast + 7 slow)
│   ├── config.py             # all settings, overridable by env var
│   ├── main.py               # app entry point
│   └── schemas.py            # Pydantic request/response models
│
├── frontend/                 # React SPA
│   ├── src/
│   │   ├── components/       # UI components and widgets
│   │   └── api.js            # API client
│   └── package.json
│
├── model/                    # ML model code + trained artifacts
│   ├── advice.py             # tyre advice from W + state
│   ├── temporal.py           # W → dry/damp/wet/drying/wetting state machine
│   ├── w_head.joblib         # trained ridge head (single-stage)
│   └── w_head_weather.joblib # trained two-stage head (weather-aware)
│
├── scripts/
│   └── predict.py            # CLI + helpers imported by the backend
│
├── data/
│   ├── labels/               # labels_*.csv, tyre_guide.csv, audit_*.csv
│   └── features/
│       └── facebook__dinov2-base/
│           ├── features.npy  # pre-computed DINOv2 embeddings (33 MB)
│           └── index.csv     # frame index (used when no frames/ dir)
│
├── .env.example              # environment variable reference
├── .gitignore
├── Dockerfile                # two-stage: Node build → Python runtime
├── pyproject.toml            # build config, pytest settings, ruff config
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Environment Variables

Copy `.env.example` and set values as needed. All have safe defaults.

| Variable | Default | Description |
|---|---|---|
| `WW_MODEL` | `model/w_head.joblib` | Path to primary model bundle |
| `WW_WEATHER_MODEL` | `model/w_head_weather.joblib` | Path to weather-aware model bundle |
| `WW_DEVICE` | `auto` | `auto` \| `cpu` \| `cuda` |
| `WW_BATCH_SIZE` | `32` | Embedding batch size |
| `WW_EMBED_CACHE` | `data/features/_api_cache` | On-disk embedding cache dir |
| `WW_EMBED_CACHE_MB` | `2048` | Max cache size (MB) |
| `WW_MAX_UPLOAD_MB` | `600` | Max video upload size |
| `WW_CORS` | `*,https://weather-whiplash.vercel.app,...` | Comma-separated CORS origins |
| `VITE_API_BASE` | *(empty — proxied via Vite)* | Frontend API base URL |

---

## Local Setup

### Prerequisites
- Python 3.11+
- Node 20+

### Backend

```bash
# Install dependencies (CPU torch by default)
pip install -r requirements.txt

# For GPU (install torch first, then the rest)
# pip install torch --index-url https://download.pytorch.org/whl/cu124
# pip install -r requirements.txt

# Install the repo as an editable package (needed for backend.* imports)
pip install -e .
```

### Frontend

```bash
cd frontend
npm install
```

---

## Run Commands

### Development

```bash
# Terminal 1 — backend (http://localhost:8000)
uvicorn backend.main:app --reload

# Terminal 2 — frontend (http://localhost:5173, proxies /api → backend)
cd frontend
npm run dev
```

### Tests

```bash
# Fast suite (no GPU needed, ~16s)
pytest

# Full suite including real DINOv2 inference (~30s, needs backbone in HF cache)
pytest --runslow
```

### Lint

```bash
ruff check .
cd frontend && npm run lint
```

---

## Deployment

### Docker (HF Spaces / Render / any container host)

The Dockerfile builds the React bundle in stage 1, then serves everything — API + SPA — from a single FastAPI process on port 7860.

```bash
docker build -t weather-whiplash .
docker run -p 7860:7860 weather-whiplash
```

The container does NOT include raw video or extracted frame images (copyrighted). It ships the pre-computed DINOv2 embeddings and tyre-derived labels instead, which is everything needed to reproduce every number in the UI.

### Vercel (frontend only)

Deploy the `frontend/` directory. The `frontend/vercel.json` rewrites `/api/*` to the backend host.

```bash
cd frontend
vercel deploy
```

Set `VITE_API_BASE` in Vercel environment settings if the backend is not at the default Render URL.

---

## API

Interactive docs: `http://localhost:8000/docs`

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check; reports model load status |
| `GET` | `/model` | Model metadata and performance figures |
| `GET` | `/races` | List of pre-scored races |
| `POST` | `/predict/frames/{tag}` | Score a pre-extracted race |
| `POST` | `/predict/video` | Upload and score a video clip |
| `GET` | `/jobs/{job_id}` | Poll async job status |
| `DELETE` | `/jobs/{job_id}` | Cancel a job |
| `GET` | `/races/{tag}/truth` | Ground-truth W series |
| `GET` | `/races/{tag}/weather` | FastF1 session weather |
| `GET` | `/races/{tag}/tyres` | Tyre compound choices |

**W** is a float in [0, 1]. **State** is one of `dry`, `damp`, `wet`, `drying`, `wetting`.

---

## Licence

[Apache 2.0](LICENSE). Broadcast footage © Formula One Management, used for non-commercial research. Not affiliated with or endorsed by Formula 1, the FIA, or any team.
