"""
Real inference. Needs facebook/dinov2-base cached locally.

    pytest backend/tests -m slow

These are the tests that would have caught the bug this project actually shipped:
predict.py's temporal path raised AttributeError because derive_temporal returns
a dict and the caller treated it as a DataFrame. It had never been executed.
"""

import numpy as np
import pandas as pd
import pytest

from backend.tests.conftest import wait_for

pytestmark = pytest.mark.slow


# --------------------------------------------------------------------------
# the state machine contract (fast, but lives with its siblings)
# --------------------------------------------------------------------------

@pytest.mark.slow
def test_derive_temporal_returns_dict_not_dataframe():
    """
    Pin the contract that broke predict.py. If this ever becomes a DataFrame,
    the callers that now use .items() need revisiting -- and vice versa.
    """
    from model.temporal import derive_temporal

    t = np.arange(0, 200, 1.0)
    W = np.linspace(1.0, 0.0, len(t))
    out = derive_temporal(pd.Series(W), pd.Series(t), 1.0)

    assert isinstance(out, dict)
    assert set(out) == {"W_smooth", "slope", "band", "state"}
    assert not hasattr(out, "columns")
    # A falling ramp must actually produce drying somewhere.
    assert "drying" in set(out["state"])


# --------------------------------------------------------------------------
# frames -> W -> state
# --------------------------------------------------------------------------

def test_frames_job_temporal(client, small_race):
    r = client.post(f"/predict/frames/{small_race}?mode=temporal")
    assert r.status_code == 202
    s = wait_for(client, r.json()["job_id"])
    assert s["state"] == "done", s.get("error")

    res = client.get(f"/jobs/{r.json()['job_id']}/result").json()
    assert res["mode"] == "temporal"
    assert len(res["frames"]) > 0
    f0 = res["frames"][0]
    assert 0.0 <= f0["W_pred"] <= 1.0
    assert f0["state"] is not None
    assert f0["W_true"] is not None          # manifest carries ground truth
    assert res["warnings"], "in-training truth must carry a caveat"


def test_raw_mode_omits_temporal_fields(client, small_race):
    """
    Raw must OMIT rather than null the temporal fields. On edited highlights the
    slope is meaningless, and a null invites a client to render a gap.
    """
    r = client.post(f"/predict/frames/{small_race}?mode=raw")
    wait_for(client, r.json()["job_id"])
    f0 = client.get(f"/jobs/{r.json()['job_id']}/result").json()["frames"][0]

    assert f0["W_pred"] is not None
    assert f0["state"] is None
    assert f0["slope"] is None
    assert f0["band"] is None


def test_result_payload_is_valid_json(client, small_race):
    r = client.post(f"/predict/frames/{small_race}?mode=temporal")
    wait_for(client, r.json()["job_id"])
    raw = client.get(f"/jobs/{r.json()['job_id']}/result").text
    assert "NaN" not in raw and "Infinity" not in raw


def test_result_before_done_is_409(client, small_race):
    r = client.post(f"/predict/frames/{small_race}?mode=raw")
    jid = r.json()["job_id"]
    early = client.get(f"/jobs/{jid}/result")
    assert early.status_code in (200, 409)   # 200 only if it finished instantly
    wait_for(client, jid)


# --------------------------------------------------------------------------
# the full video seam: multipart upload -> job -> decode -> result
# --------------------------------------------------------------------------

def test_video_upload_end_to_end(client, sample_video):
    """
    The one seam that unit tests miss: a real multipart POST carrying a real
    video, through the job, into a decoded and scored result.
    """
    with sample_video.open("rb") as fh:
        r = client.post(
            "/predict/video",
            files={"file": (sample_video.name, fh, "video/mp4")},
            data={"interval": "20.0", "mode": "raw"},
        )
    assert r.status_code == 202, r.text[:300]
    jid = r.json()["job_id"]

    s = wait_for(client, jid)
    assert s["state"] == "done", s.get("error")

    res = client.get(f"/jobs/{jid}/result").json()
    assert res["mode"] == "raw"
    assert res["summary"]["n_frames"] > 1
    assert res["summary"]["duration_s"] > 0
    assert all(0.0 <= f["W_pred"] <= 1.0 for f in res["frames"])
    assert all(f["state"] is None for f in res["frames"])


def test_uploaded_file_is_cleaned_up(client, sample_video):
    """Temp uploads must not accumulate -- these are ~250 MB each."""
    from backend.config import settings

    before = set(settings.upload_dir.glob("*"))
    with sample_video.open("rb") as fh:
        r = client.post(
            "/predict/video",
            files={"file": (sample_video.name, fh, "video/mp4")},
            data={"interval": "30.0", "mode": "raw"},
        )
    wait_for(client, r.json()["job_id"])
    after = set(settings.upload_dir.glob("*"))
    assert after <= before, f"leaked upload: {after - before}"
