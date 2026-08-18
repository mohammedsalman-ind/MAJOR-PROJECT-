"""
Shared fixtures.

Tests split into two speeds:

  default        pytest backend/tests
                 19 tests, no backbone needed -- routing, validation, schemas,
                 dataset reads, job cancellation. Seconds, runs anywhere.

  with backbone  pytest backend/tests --runslow
                 adds 7 tests driving real DINOv2 inference. Needs
                 facebook/dinov2-base in the local HF cache (~330 MB) and about
                 30s to warm up.

The split matters because the backbone is genuinely absent on some machines here
-- the ARM laptop did not have it cached -- and a suite that cannot run at all on
the dev machine is a suite nobody runs. Marked tests are SKIPPED rather than
merely marked, because pytest runs marked tests by default and a suite that
silently needs a 330 MB download is not a default anyone wants.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.config import settings  # noqa: E402
from backend.main import app  # noqa: E402


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="also run tests that need the DINOv2 backbone (~330 MB, ~30s warmup)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs the DINOv2 backbone")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="needs --runslow (DINOv2 backbone)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def small_race():
    """
    Smallest extracted race, to keep real-inference tests quick.

    SKIPS rather than errors when there is nothing to pick. `data/` is
    gitignored, so a CI checkout has no frames at all -- iterdir() on a missing
    directory raises, which would turn "this machine has no data" into a red
    build indistinguishable from a real failure.
    """
    import pandas as pd
    if not settings.frames_dir.is_dir():
        pytest.skip("no data/frames on this machine (normal in CI)")
    best = None
    for d in settings.frames_dir.iterdir():
        man = d / "manifest.csv"
        if d.is_dir() and not d.name.startswith("_") and man.exists():
            n = len(pd.read_csv(man))
            if best is None or n < best[0]:
                best = (n, d.name)
    if best is None:
        pytest.skip("no extracted frames available")
    return best[1]


@pytest.fixture(scope="session")
def any_race(client):
    """Any race the API will actually serve, from frames or the cached index."""
    races = client.get("/races").json()
    if not races:
        pytest.skip("no races available (no data/frames and no feature cache)")
    return races[0]["tag"]


@pytest.fixture(scope="session")
def sample_video():
    raw = settings.frames_dir.parent / "raw"
    if not raw.is_dir():
        pytest.skip("no data/raw on this machine (normal in CI)")
    vids = sorted(raw.glob("*.mp4*"), key=lambda p: p.stat().st_size)
    if not vids:
        pytest.skip("no videos in data/raw")
    return vids[0]


def wait_for(client, job_id, timeout=600):
    """Poll a job to a terminal state."""
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/jobs/{job_id}").json()
        if s["state"] in ("done", "failed", "cancelled"):
            return s
        time.sleep(0.4)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")
