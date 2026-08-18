"""
Weather Whiplash inference API.

    uvicorn backend.main:app --reload

The bundle loads at startup; the DINOv2 backbone loads on first inference. A
machine without the backbone in its HF cache still boots and serves /model,
/races and /health (reporting `degraded`) rather than crash-looping.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import settings
from backend.routers import health, races
from backend.routers.predict import jobs_router
from backend.routers.predict import router as predict_router
from backend.services.jobs import store
from backend.services.model import registry

log = logging.getLogger("weather-whiplash")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        registry.load_bundle()
        b = registry.bundle
        log.info("loaded %s (%s, %d-dim) on %s",
                 settings.model_path.name, b["backbone"], b["feature_dim"],
                 registry.device)
    except Exception as exc:
        # Do not abort startup. /health will report this, which is far easier to
        # diagnose than a container that will not come up.
        log.error("model bundle failed to load: %s", exc)
    yield
    store.shutdown()


app = FastAPI(
    title="Weather Whiplash",
    version="0.1.0",
    summary="Track wetness (W) and derived condition state from F1 broadcast video.",
    description=(
        "Predicts a wetness scalar W in [0,1] per frame, and optionally runs the "
        "shared state machine over W to derive dry/damp/wet/drying/wetting.\n\n"
        "**The model is effectively blind to the wet end** (MAE 0.539 on `wet`). "
        "See `GET /model` for measured limitations before trusting any output."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.include_router(health.router)
app.include_router(predict_router)
app.include_router(jobs_router)
app.include_router(races.router)


@app.exception_handler(FileNotFoundError)
async def not_found(_, exc: FileNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def bad_value(_, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def global_exception_handler(_, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": str(exc) or "Internal server error"})



# --------------------------------------------------------------------------
# Built frontend, served from this same process when it exists.
#
# In development the UI runs on Vite and reaches the API through its /api proxy,
# so nothing below is involved. In a container there is one process and one
# origin: the API keeps its root paths and the SPA is mounted last, so an
# explicit route always wins over the catch-all.
#
# Mounted only if the build is present, so `uvicorn backend.main:app` still
# works on a machine that has never run `npm run build`.
# --------------------------------------------------------------------------
_static = Path(__file__).parent / "static"

if (_static / "index.html").exists():
    app.mount("/", StaticFiles(directory=_static, html=True), name="ui")
    log.info("serving built frontend from %s", _static)
else:
    @app.get("/", include_in_schema=False)
    def root():
        return {"service": "weather-whiplash", "docs": "/docs",
                "health": "/health",
                "note": "no frontend build here; run the Vite dev server"}
