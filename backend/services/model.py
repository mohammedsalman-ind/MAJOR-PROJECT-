"""
Model lifecycle.

Two things load here, and they load DIFFERENTLY on purpose:

  bundle    43 KB of joblib sitting next to the code. Loaded eagerly at startup;
            if it is missing that is a deployment error and should be loud.

  backbone  ~330 MB of DINOv2 pulled from the HF cache (or the network on a cold
            machine). Loaded LAZILY on first inference, behind a lock.

The laziness is not an optimisation, it is what lets the service boot and answer
/health, /model and /races on a machine where the backbone is unavailable --
reporting `degraded` instead of crash-looping. That is the actual situation on
the ARM laptop, where facebook/dinov2-base is not in the local HF cache.

`scripts/predict.py` reloads the processor and the backbone on every call to
embed_images(), which is fine for a one-shot CLI and fatal for a server. This
class holds them instead and hands them to that same function, so there is still
exactly one implementation of the embedding.
"""

import threading

import numpy as np

from backend.config import LIMITATIONS, PERFORMANCE, settings


class ModelNotReady(RuntimeError):
    """Backbone could not be loaded. Distinct from a bad request."""


class ModelRegistry:
    def __init__(self):
        self._bundle = None
        self._weather_bundle = None
        self._proc = None
        self._backbone = None
        self._device = None
        self._lock = threading.Lock()
        self._backbone_error: str | None = None

    # -- bundle ------------------------------------------------------------

    def load_bundle(self):
        """Eager. Called once from the app lifespan."""
        import joblib

        if not settings.model_path.exists():
            raise FileNotFoundError(f"model bundle not found: {settings.model_path}")
        self._bundle = joblib.load(settings.model_path)

        # Optional weather-aware two-stage head. Absent is a normal state, not
        # an error -- it needs session weather, which an uploaded clip never has.
        if settings.weather_model_path.exists():
            try:
                wb = joblib.load(settings.weather_model_path)
                if wb.get("mode") == "two_stage_weather":
                    self._weather_bundle = wb
            except Exception:
                self._weather_bundle = None
        return self._bundle

    @property
    def weather_bundle(self):
        """The optional head, or None. Never raises -- absence is expected."""
        return self._weather_bundle

    @property
    def weather_head_loaded(self) -> bool:
        return self._weather_bundle is not None

    @property
    def bundle(self):
        if self._bundle is None:
            raise ModelNotReady("bundle not loaded")
        return self._bundle

    @property
    def bundle_loaded(self) -> bool:
        return self._bundle is not None

    @property
    def backbone_loaded(self) -> bool:
        return self._backbone is not None

    @property
    def backbone_error(self) -> str | None:
        return self._backbone_error

    # -- device ------------------------------------------------------------

    @property
    def device(self) -> str:
        if self._device is None:
            if settings.device != "auto":
                self._device = settings.device
            else:
                try:
                    import torch
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    self._device = "cpu"
        return self._device

    # -- backbone ----------------------------------------------------------

    def ensure_backbone(self):
        """
        Load the vision backbone if it is not up yet. Double-checked under a lock
        so two concurrent first-requests cannot each pull 330 MB.
        """
        if self._backbone is not None:
            return self._proc, self._backbone

        with self._lock:
            if self._backbone is not None:
                return self._proc, self._backbone
            name = self.bundle["backbone"]
            try:
                from transformers import AutoImageProcessor, AutoModel
                proc = AutoImageProcessor.from_pretrained(name)
                model = AutoModel.from_pretrained(name).to(self.device).eval()
            except Exception as exc:
                self._backbone_error = f"{type(exc).__name__}: {exc}"
                raise ModelNotReady(
                    f"could not load backbone {name!r} on device {self.device!r}: "
                    f"{self._backbone_error}"
                ) from exc
            self._proc, self._backbone = proc, model
            self._backbone_error = None
            return proc, model

    # -- inference ---------------------------------------------------------

    def embed(self, images, progress=None) -> np.ndarray:
        """
        Images -> (n, feature_dim) float32.

        Delegates to scripts/predict.py::embed_images with the preloaded
        processor and model injected, so the CLI and the API cannot drift in how
        they pool tokens (CLS concatenated with the mean of the patch tokens --
        get that wrong and the features land somewhere the head has never seen).
        """
        proc, model = self.ensure_backbone()
        import predict as predict_cli

        X = predict_cli.embed_images(
            images,
            self.bundle["backbone"],
            self.device,
            batch_size=settings.batch_size,
            proc=proc,
            model=model,
            progress=progress,
        )
        expected = self.bundle["feature_dim"]
        if X.shape[1] != expected:
            raise ModelNotReady(
                f"feature dim {X.shape[1]} != {expected} expected by the head"
            )
        return X

    def predict_w(self, X, weather=None) -> np.ndarray:
        """
        Features -> W, clipped to the valid range.

        `weather` is an optional (n, 3) array of Rainfall / TrackTemp / Humidity
        in the order the weather bundle records. Supply it and the two-stage
        weather head runs instead; omit it and the single ridge head does, which
        is the only option for an uploaded clip because it has no session.

        Falling back silently is deliberate: the API must never refuse to predict
        because weather happens to be missing, and it must never quote the
        weather head's error for a run the weather head did not make. Callers
        that need to know which one ran should check `weather_head_loaded` and
        pass weather explicitly.
        """
        wb = self.weather_bundle
        if weather is None or wb is None:
            return np.clip(self.bundle["model"].predict(X), 0.0, 1.0)

        weather = np.asarray(weather, dtype=float)
        if weather.ndim == 1:
            weather = np.tile(weather, (len(X), 1))
        if weather.shape != (len(X), len(wb["weather_cols"])):
            raise ModelNotReady(
                f"weather must be (n, {len(wb['weather_cols'])}) in order "
                f"{wb['weather_cols']}, got {weather.shape}")

        # A NaN here would raise inside the gate and fail the whole request. The
        # weather head is an optimisation, never a dependency, so anything wrong
        # with the weather drops us back to the head that needs none. This fired
        # for real: 2021 Belgian has a rain flag and no temperatures.
        if not np.isfinite(weather).all():
            return np.clip(self.bundle["model"].predict(X), 0.0, 1.0)

        XW = np.hstack([X, weather])
        gate_p = wb["gate"].predict_proba(XW)[:, 1]
        wet = np.clip(wb["wet_head"].predict(XW), 0.0, 1.0)
        a, b = wb["ramp"]["a"], wb["ramp"]["b"]
        return np.clip(np.clip((gate_p - a) / max(b - a, 1e-9), 0.0, 1.0) * wet, 0.0, 1.0)

    def head_info(self, used_weather: bool) -> dict:
        """
        Which head actually produced a set of predictions, and its own error.

        A run must carry its OWN accuracy. The two heads are measured on
        different feature sets and differ by a wide margin (MAE 0.1677 against
        0.1227), so showing one number beside the other's output is the exact
        kind of mismatch this repo keeps having to fix. `used_weather` is the
        fact, not a request -- pass what actually happened.
        """
        if used_weather and self._weather_bundle is not None:
            cv = self._weather_bundle["cv"]
            return {
                "name": "two_stage_weather",
                "label": "Two-stage + weather",
                "used_weather": True,
                "detail": "Gate on 'is there water', then a wetness head fitted "
                          "only on wet frames, with session weather as extra "
                          "input. Available because this race has a known session.",
                # Definitions, because both of these read stronger than
                # they are and a client that guesses will overstate the model:
                #   high_w_recall  frames with TRUE W > 0.7 that scored >= 0.4.
                #                  0.4 is the DAMP band -- it says the model
                #                  noticed water, not that it graded it. The
                #                  wet_mae of 0.53 is what grading looks like.
                #   dry_fpr        genuinely dry frames scored >= THRESH_DAMP,
                #                  i.e. dry called damp OR wetter, not "wet".
                "mae": round(float(cv["mae"]), 4),
                "r2": round(float(cv["r2"]), 4),
                "dry_false_positive_rate": round(float(cv["dry_fpr"]), 4),
                "high_w_recall": round(float(cv["high_w_recall"]), 4),
                "band_accuracy": round(float(cv["band_accuracy"]), 4),
            }
        return {
            "name": "ridge",
            "label": "Single ridge head",
            "used_weather": False,
            "detail": "One frame in, one wetness score out. The only option for "
                      "an uploaded clip, which has no session and therefore no "
                      "weather to look up.",
            "mae": PERFORMANCE["mae"],
            "r2": PERFORMANCE["r2"],
            "dry_false_positive_rate": None,
            "high_w_recall": None,
            "band_accuracy": None,
        }

    # -- reporting ---------------------------------------------------------

    def info(self) -> dict:
        b = self.bundle
        return {
            "backbone": b["backbone"],
            "head": b.get("head", "ridge"),
            "feature_dim": b["feature_dim"],
            "crop_left_frac": b["crop_left_frac"],
            "short_side": b["short_side"],
            "n_train": b.get("n_train", 0),
            "n_races": b.get("n_races", 0),
            "trained_on_filtered_subset": bool(b.get("shot_filtered", False)),
            "performance": PERFORMANCE,
            "limitations": LIMITATIONS,
            "weather_head": (
                None if self._weather_bundle is None else {
                    "available": True,
                    "requires": self._weather_bundle["weather_cols"],
                    "used_when": "session weather is known; never for uploaded clips",
                    "ramp_selected_by": self._weather_bundle.get("ramp_selected_by"),
                    "performance": self._weather_bundle["cv"],
                }
            ),
        }


registry = ModelRegistry()
