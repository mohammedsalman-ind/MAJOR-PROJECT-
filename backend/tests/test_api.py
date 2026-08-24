"""Routing, validation, schemas and dataset reads. No backbone required."""

import pytest

# --------------------------------------------------------------------------
# health / model
# --------------------------------------------------------------------------

def test_health_reports_bundle(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["bundle_loaded"] is True
    assert body["device"] in ("cpu", "cuda")


def test_model_reports_unfiltered_metric(client):
    """
    Regression guard for the trap this project actually fell into: the bundle's
    own cv_mae (0.1692) was measured on the shot-filtered subset it trained on
    and is optimistic. The API must publish the unfiltered figure.
    """
    m = client.get("/model").json()
    assert m["performance"]["mae"] == 0.1677
    assert m["performance"]["n_frames"] == 5657
    assert m["trained_on_filtered_subset"] is True
    assert m["performance"]["mae"] != 0.1692


def test_weather_head_is_optional_and_described(client):
    """
    The weather head may or may not be installed. Either is valid -- but if it is
    there, /model must say what it needs, because it cannot serve an uploaded
    clip and a caller has to be able to tell.
    """
    wh = client.get("/model").json()["weather_head"]
    if wh is None:
        return
    assert wh["requires"] == ["Rainfall", "TrackTemp", "Humidity"]
    assert wh["performance"]["mae"] < 0.1677, "weather head should beat the single head"
    assert "upload" in wh["used_when"]


def test_predict_w_falls_back_without_weather():
    """
    No weather -> the single ridge head, always. An uploaded clip has no session,
    and the API must never refuse to predict just because weather is missing.
    """
    import numpy as np

    from backend.services.model import registry

    X = np.random.RandomState(0).normal(size=(6, 1536)).astype("float32")
    plain = registry.predict_w(X)
    assert plain.shape == (6,) and ((plain >= 0) & (plain <= 1)).all()

    if registry.weather_head_loaded:
        wet = registry.predict_w(X, np.array([1.0, 15.0, 90.0]))
        assert not np.allclose(plain, wet), "weather was passed but changed nothing"


def test_predict_w_rejects_wrong_weather_shape():
    import numpy as np
    import pytest as _pytest

    from backend.services.model import ModelNotReady, registry

    if not registry.weather_head_loaded:
        _pytest.skip("weather head not installed")
    X = np.zeros((5, 1536), dtype="float32")
    with _pytest.raises(ModelNotReady):
        registry.predict_w(X, np.zeros((2, 3)))


def test_model_publishes_limitations(client):
    m = client.get("/model").json()
    assert len(m["limitations"]) >= 5
    # The wet blindness is the headline caveat; it must not quietly drop out.
    assert any("wet" in lim.lower() for lim in m["limitations"])


# --------------------------------------------------------------------------
# races / ground truth
# --------------------------------------------------------------------------

def test_races_listed(client):
    races = client.get("/races").json()
    if not races:
        import pytest as _p
        _p.skip("no data on this machine (normal in CI)")
    assert len(races) > 0
    assert all("tag" in r and "n_frames" in r for r in races)


def test_races_excludes_scratch_dirs(client):
    tags = [r["tag"] for r in client.get("/races").json()]
    assert not any(t.startswith("_") for t in tags)


def test_truth_from_manifest(client, small_race):
    t = client.get(f"/races/{small_race}/truth").json()
    assert t["source"] == "manifest"
    assert t["n_points"] > 0
    assert "video_time_s" in t["points"][0]


def test_truth_json_has_no_nan(client, small_race):
    """NaN is not valid JSON and silently breaks strict clients."""
    r = client.get(f"/races/{small_race}/truth")
    assert "NaN" not in r.text and "Infinity" not in r.text


def test_truth_unknown_race_404(client):
    assert client.get("/races/not_a_race/truth").status_code == 404


def test_truth_bad_source_422(client, small_race):
    r = client.get(f"/races/{small_race}/truth?source=bogus")
    assert r.status_code == 422


# --------------------------------------------------------------------------
# session weather -- FastF1 columns that sat unread in labels_*.csv
# --------------------------------------------------------------------------

def test_weather_served(client):
    """2019 German is wet and warm, so every field should be populated."""
    w = client.get("/races/2019_German_R/weather").json()
    assert w["available"] is True
    assert w["rained"] is True
    assert 0.0 <= w["rainfall_frac"] <= 1.0
    for k in ("track_temp_c", "air_temp_c", "humidity_pct"):
        assert w[k] is not None and w[k]["min"] <= w[k]["mean"] <= w[k]["max"]


def test_weather_dry_race_reports_no_rain(client):
    w = client.get("/races/2024_Qatar_R/weather").json()
    assert w["rained"] is False and w["rainfall_frac"] == 0.0


def test_weather_handles_race_with_no_temperatures(client):
    """
    2021 Belgian was labelled by hand -- FastF1 had no usable session stream, so
    it carries a Rainfall flag and nothing else. Must not 500 or invent numbers.
    """
    w = client.get("/races/2021_Belgian_R/weather").json()
    assert w["rained"] is True
    assert w["track_temp_c"] is None and w["humidity_pct"] is None


def test_weather_json_has_no_nan(client):
    r = client.get("/races/2019_German_R/weather")
    assert "NaN" not in r.text and "Infinity" not in r.text


def test_weather_unknown_race_404(client):
    assert client.get("/races/not_a_race/weather").status_code == 404


# --------------------------------------------------------------------------
# tyre history -- what the field ran, NOT a model recommendation
# --------------------------------------------------------------------------

def test_tyres_wet_race(client):
    """2020 Turkish ran start to finish on wet-weather rubber."""
    t = client.get("/races/2020_Turkish_R/tyres").json()
    assert t["circuit"] == "Turkish"
    assert t["wet_share"] > 0.99 and t["slick_share"] == 0.0
    assert {c["name"] for c in t["compounds"]} == {"INTERMEDIATE", "WET"}
    assert all(c["wet_weather"] for c in t["compounds"])


def test_tyres_dry_race(client):
    """Monza 2024: no wet-weather rubber at all, and hard dominates."""
    t = client.get("/races/2024_Italian_R/tyres").json()
    assert t["wet_share"] == 0.0
    hard = next(c for c in t["compounds"] if c["name"] == "HARD")
    assert hard["lap_share"] > 0.5 and hard["median_stint_laps"] > 0


def test_tyres_counts_legacy_compounds(client):
    """
    2018 ran ULTRASOFT. A hardcoded [SOFT, MEDIUM, HARD] silently dropped 447 of
    that race's 1,252 laps, so slick_share must account for the legacy names.
    """
    t = client.get("/races/2018_German_R/tyres").json()
    names = {c["name"] for c in t["compounds"]}
    assert "ULTRASOFT" in names
    assert t["slick_share"] + t["wet_share"] + t["unknown_share"] == pytest.approx(1.0, abs=0.02)


def test_tyres_shares_are_consistent(client):
    """Every race: the compound shares must add up to what the summary claims."""
    for tag in ("2019_German_R", "2022_Monaco_R", "2024_Qatar_R"):
        t = client.get(f"/races/{tag}/tyres").json()
        total = sum(c["lap_share"] for c in t["compounds"])
        assert total == pytest.approx(t["slick_share"] + t["wet_share"], abs=0.02), tag


def test_tyres_unknown_race_404(client):
    assert client.get("/races/not_a_race/tyres").status_code == 404


def test_weather_features_never_produce_nan_for_any_race(client):
    """
    Regression: the weather fill must come from the BUNDLE, not from the race
    being scored.

    2021 Belgian carries a rainfall flag and no temperatures at all, so its own
    median is NaN, `fillna` filled nothing, and the gate raised
    `Input X contains NaN` -- analysis failed for that race and only that race.
    The fill is a preprocessing statistic and has to travel with the model.
    """
    import numpy as np
    import pandas as pd
    import pytest as _pytest

    from backend.config import settings
    from backend.services.model import registry

    if not registry.weather_head_loaded:
        _pytest.skip("weather head not installed")
    fill = registry.weather_bundle.get("weather_fill")
    assert fill is not None, "bundle must carry the frozen weather fill"

    from backend.services.inference import _weather_matrix

    # data/ is gitignored, so a CI checkout has no manifests to walk. Skipping
    # keeps "this machine has no data" distinguishable from a real regression.
    if not settings.frames_dir.is_dir():
        _pytest.skip("no data/frames on this machine (normal in CI)")

    for d in sorted(settings.frames_dir.iterdir()):
        man_path = d / "manifest.csv"
        if not d.is_dir() or not man_path.exists():
            continue
        man = pd.read_csv(man_path)
        if "session_time_s" not in man:
            continue
        wx = man[["session_time_s"]].copy()
        wx["race"] = d.name
        W = _weather_matrix(wx, labels_dir=settings.labels_dir, fill=fill)
        assert np.isfinite(W).all(), f"{d.name} produced non-finite weather features"


@pytest.mark.slow
def test_belgian_2021_analyses_without_error(client):
    """The race that actually broke. End to end through the API."""
    import time

    r = client.post("/predict/frames/2021_Belgian_R?mode=raw")
    assert r.status_code in (200, 202), r.text
    body = r.json()
    if "job_id" in body:
        for _ in range(600):
            s = client.get(f"/jobs/{body['job_id']}").json()
            if s["state"] in ("done", "failed"):
                break
            time.sleep(0.5)
        assert s["state"] == "done", f"analysis failed: {s.get('error')}"
        body = client.get(f"/jobs/{body['job_id']}/result").json()
    assert body["frames"] and body["head"] is not None


def test_head_info_reports_the_head_that_actually_ran():
    """
    A run must carry its OWN error. The two heads differ by a wide margin, so
    quoting one beside the other's output is exactly the mismatch this guards.
    """
    from backend.config import PERFORMANCE
    from backend.services.model import registry

    plain = registry.head_info(used_weather=False)
    assert plain["name"] == "ridge"
    assert plain["used_weather"] is False
    assert plain["mae"] == PERFORMANCE["mae"]

    wx = registry.head_info(used_weather=True)
    if not registry.weather_head_loaded:
        assert wx["name"] == "ridge", "no weather head installed -> must fall back"
        return
    assert wx["name"] == "two_stage_weather" and wx["used_weather"] is True
    assert wx["mae"] < plain["mae"], "the weather head should be the better one"
    assert wx["high_w_recall"] is not None


# --------------------------------------------------------------------------
# upload validation
# --------------------------------------------------------------------------

def test_unknown_frames_dir_404(client):
    assert client.post("/predict/frames/nope").status_code == 404


def test_rejects_non_video_suffix(client):
    r = client.post("/predict/video",
                    files={"file": ("notes.txt", b"hello", "text/plain")},
                    data={"interval": "1.0"})
    assert r.status_code == 415


def test_rejects_empty_file(client):
    r = client.post("/predict/video",
                    files={"file": ("clip.mp4", b"", "video/mp4")},
                    data={"interval": "1.0"})
    assert r.status_code == 422


@pytest.mark.parametrize("bad", ["0.001", "999", "-1"])
def test_rejects_out_of_range_interval(client, bad):
    r = client.post("/predict/video",
                    files={"file": ("clip.mp4", b"data", "video/mp4")},
                    data={"interval": bad})
    assert r.status_code == 422


def test_oversized_upload_rejected(client, monkeypatch):
    from backend.config import settings
    monkeypatch.setattr(settings, "max_upload_bytes", 10)
    r = client.post("/predict/video",
                    files={"file": ("clip.mp4", b"x" * 5000, "video/mp4")},
                    data={"interval": "1.0"})
    assert r.status_code == 413


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------

def test_unknown_job_404(client):
    assert client.get("/jobs/deadbeef").status_code == 404
    assert client.get("/jobs/deadbeef/result").status_code == 404
    assert client.delete("/jobs/deadbeef").status_code == 404
    assert client.post("/jobs/deadbeef/cancel").status_code == 404


def test_cancel_flag_stops_worker():
    """
    Cancellation is cooperative -- the worker sees it at its next progress
    checkpoint. Uses a fake job so it does not need the backbone.
    """
    import time

    from backend.services.jobs import store

    started = {"n": 0}

    def work(progress):
        for i in range(200):
            progress("looping", i, 200)   # raises once cancelled
            started["n"] = i
            time.sleep(0.01)
        return {"finished": True}

    job = store.submit(work)
    while job.state != "running":
        time.sleep(0.01)
    time.sleep(0.05)
    assert store.cancel(job.id) is True

    for _ in range(200):
        if job.state == "cancelled":
            break
        time.sleep(0.05)
    assert job.state == "cancelled"
    assert started["n"] < 199, "worker ran to completion despite cancel"


def test_delete_running_job_also_cancels():
    """Deleting must not orphan a thread that keeps burning CPU."""
    import time

    from backend.services.jobs import store

    def work(progress):
        for i in range(200):
            progress("looping", i, 200)
            time.sleep(0.01)
        return {}

    job = store.submit(work)
    while job.state != "running":
        time.sleep(0.01)
    assert store.delete(job.id) is True
    assert store.get(job.id) is None      # forgotten by the store...

    for _ in range(200):
        if job.state == "cancelled":
            break
        time.sleep(0.05)
    assert job.state == "cancelled"        # ...but the worker still stopped


# --------------------------------------------------------------------------
# gap handling, junk frames, clip trend, embedding cache
# --------------------------------------------------------------------------

def test_contiguous_runs_split_at_gaps():
    """
    rolling_slope builds its x-axis from interval_s alone and never reads the
    timestamps, so a hole in the sampling must break the series -- otherwise a
    96-second gap (2023 Dutch has one) is treated as one step and the slope
    across it is wrong by the ratio of the gap to the interval.
    """
    import numpy as np

    from backend.services.inference import _contiguous_runs

    assert _contiguous_runs(np.array([0., 1., 2., 3., 60., 61., 62.])) == [(0, 4), (4, 7)]
    assert _contiguous_runs(np.arange(5.0)) == [(0, 5)]
    assert _contiguous_runs(np.array([])) == []


def test_clip_trend_reads_direction_across_a_clip():
    """
    Per-frame slope needs 45 consecutive seconds; the median highlight shot is
    1 second, so on edited footage it is undefined almost everywhere. The
    clip-level trend answers the weaker, answerable question instead.
    """
    from model.temporal import clip_trend

    assert clip_trend([1.0] * 10 + [0.5] * 10 + [0.0] * 10)["direction"] == "improving"
    assert clip_trend([0.0] * 10 + [0.5] * 10 + [1.0] * 10)["direction"] == "worsening"
    assert clip_trend([0.4] * 30)["direction"] == "steady"
    assert clip_trend([0.5, 0.5]) is None, "too few frames to claim a direction"


def test_advice_gives_a_band_call_without_a_state():
    """
    from_clip asks recommend() for a band-only verdict by passing state=None.
    Guarding on `state is None` used to short-circuit that to "No reading",
    which silently broke the tyre call on every dry race.
    """
    from model.advice import recommend

    assert recommend(None, None, 0.02)["tyre"] == "slick"
    assert recommend(None, None, 0.5)["tyre"] == "intermediate"
    assert recommend(None, None, 0.95)["tyre"] == "wet"
    assert recommend(None, None, None)["headline"] == "No reading"


def test_frame_quality_prefers_the_human_verdict():
    """audit_*.csv is a person looking at the frame; it outranks the filter."""
    from backend.services import dataset

    q = dataset.frame_quality("2021_Belgian_R")
    assert q, "2021 Belgian has an audit file, so this must not be empty"
    assert set(q.values()) <= {"ok", "no_track", "audited_out"}
    assert sum(v == "audited_out" for v in q.values()) == 25
    assert dataset.frame_quality("not_a_race") == {}


def test_frames_without_track_do_not_move_the_reading():
    """
    Regression guard for the worst failure this project produced. 2021 Belgian
    was abandoned for standing water, and its clip ends on grandstand shots
    scoring 0.000. Left in the series they dragged smoothed W down, manufactured
    a drying trend, and advised slicks.
    """
    import numpy as np

    from backend.services.inference import _assemble

    files = [f"f{i}.jpg" for i in range(60)]
    W = np.array([0.8] * 50 + [0.0] * 10)      # wet clip ending on ten junk frames
    times = np.arange(60.0)
    quality = {f: "ok" for f in files[:50]}
    quality.update({f: "audited_out" for f in files[50:]})

    _, summary, advice = _assemble(W, times, 1.0, "temporal", files=files, quality=quality)
    trend = summary["clip_trend"]
    assert trend["direction"] == "steady", trend
    assert trend["last"] > 0.5, "junk zeros must not pull the tail down"
    assert advice["tyre"] in ("wet", "intermediate")

    # Without the flags the junk drags the tail down -- the actual mechanism.
    _, s2, _ = _assemble(W, times, 1.0, "temporal", files=files, quality=None)
    assert s2["clip_trend"]["last"] < trend["last"]


def test_thresholds_are_served_not_guessed():
    """The client had drifted to 0.25 for damp and printed it as the backend's."""
    import numpy as np

    from backend.services.inference import _assemble
    from model.temporal import THRESH_DAMP, THRESH_WET

    _, summary, _ = _assemble(np.array([0.1, 0.2, 0.3]), np.arange(3.0), 1.0, "raw")
    assert summary["thresholds"] == {"damp": THRESH_DAMP, "wet": THRESH_WET}
    assert summary["thresholds"]["damp"] == 0.30


def test_embed_cache_roundtrip_and_key_sensitivity(tmp_path, monkeypatch):
    import numpy as np

    from backend.config import settings
    from backend.services import embed_cache

    monkeypatch.setattr(settings, "embed_cache_dir", tmp_path)
    X = np.random.rand(4, 8).astype(np.float32)
    t = np.arange(4.0)

    assert embed_cache.get("nope") is None
    embed_cache.put("k1", X, t)
    got = embed_cache.get("k1")
    assert got is not None and np.allclose(got[0], X) and np.allclose(got[1], t)

    # The preprocessing contract is part of the key: changing the crop must not
    # silently serve features the head has never seen.
    b1 = {"backbone": "b", "feature_dim": 8, "crop_left_frac": 0.18, "short_side": 256}
    b2 = {**b1, "crop_left_frac": 0.0}
    assert embed_cache.key_for_race("x", b1) != embed_cache.key_for_race("x", b2)


def test_cors_headers(client):
    """Ensure preflight OPTIONS and cross-origin GET requests return Access-Control-Allow-Origin."""
    for origin in ("https://weather-whiplash.vercel.app", "https://weatherwhiplash.vercel.app"):
        opt = client.options(
            "/jobs/c6f52430338d",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert opt.status_code == 200
        assert opt.headers.get("access-control-allow-origin") in (origin, "*")

        res = client.get("/health", headers={"Origin": origin})
        assert res.status_code == 200
        assert res.headers.get("access-control-allow-origin") in (origin, "*")

