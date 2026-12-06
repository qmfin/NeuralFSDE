"""Pretrained zero-shot forecasters for the COVID-19 rolling-origin study
(Appendix C.1), reported out of competition because their public training
corpora plausibly contain COVID-19 series:

    chronos : amazon/chronos-bolt-small (package ``chronos-forecasting``);
              the median quantile is the point forecast.
    timesfm : google/timesfm-2.5-200m-pytorch (package ``timesfm``); the
              point head is the forecast.

Zero-shot: the context is the 60-day window ending at the origin, one
univariate series per channel (cases and deaths per million per day, not log
transformed; both models normalise their inputs internally), forecast in one
batched call of 14 steps, without training or tuning. The forecast continues
the observed window, so the in-window trajectory is the observed series,
m(t0) = y(t0), and the persistence-anchored forecast of
``train_freeform_window`` is the model's own forecast. Both forecasts are
deterministic, so the three seed directories of a (slice, origin) hold
identical numbers.

Runs on CPU, Chronos with one intra-op thread and TimesFM with two. The
weights are downloaded from the Hugging Face Hub on first use.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only; before torch

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import FORECAST_H, WINDOW_DAYS  # noqa: E402
from train_freeform_window import (  # noqa: E402
    persistence_anchored_forecast_metrics, window_bounds,
)

METHODS = ["chronos", "timesfm"]
MODEL_ID = {
    "chronos": "amazon/chronos-bolt-small",
    "timesfm": "google/timesfm-2.5-200m-pytorch",
}
PACKAGE = {"chronos": "chronos-forecasting", "timesfm": "timesfm"}
N_THREADS = {"chronos": 1, "timesfm": 2}
TIMESFM_MAX_CONTEXT = 64   # >= the 60-day context (TimesFM pads it to 64)
TIMESFM_MAX_HORIZON = 16   # >= the 14-day horizon


def model_version_string(method: str) -> str:
    try:
        from importlib.metadata import version
        pkg_ver = version(PACKAGE[method])
    except Exception:
        pkg_ver = "unknown"
    return f"{MODEL_ID[method]} ({PACKAGE[method]} {pkg_ver})"


def load_model(method: str):
    """Load (and for TimesFM compile) the pretrained model once, on CPU."""
    torch.set_num_threads(N_THREADS[method])
    if method == "chronos":
        from chronos import BaseChronosPipeline

        return BaseChronosPipeline.from_pretrained(
            MODEL_ID["chronos"], device_map="cpu", torch_dtype=torch.float32
        )
    if method == "timesfm":
        import timesfm

        model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            MODEL_ID["timesfm"])
        model.compile(
            timesfm.ForecastConfig(
                max_context=TIMESFM_MAX_CONTEXT,
                max_horizon=TIMESFM_MAX_HORIZON,
                normalize_inputs=True,   # internal standardisation; raw in/out
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
        return model
    raise ValueError(f"method must be one of {METHODS}; got {method!r}")


def point_forecast(method: str, model, ctx_c: np.ndarray, ctx_d: np.ndarray,
                   H: int) -> tuple[np.ndarray, np.ndarray]:
    """H-step point forecasts of the two channels from their contexts."""
    torch.set_num_threads(N_THREADS[method])
    if method == "chronos":
        ctx = [torch.tensor(ctx_c, dtype=torch.float32),
               torch.tensor(ctx_d, dtype=torch.float32)]
        with torch.inference_mode():
            q, _mean = model.predict_quantiles(
                ctx, prediction_length=H, quantile_levels=[0.5]
            )
        return (q[0, :, 0].numpy().astype(np.float64),
                q[1, :, 0].numpy().astype(np.float64))
    ctx = [np.ascontiguousarray(ctx_c, dtype=np.float32),
           np.ascontiguousarray(ctx_d, dtype=np.float32)]
    with torch.inference_mode():
        point, _quant = model.forecast(horizon=H, inputs=ctx)
    point = np.asarray(point, dtype=np.float64)  # (2, H)
    return point[0, :H], point[1, :H]


def forecast_window(method: str, model, slc: dict, origin: int) -> dict:
    """metrics.json content (without the seed) of one zero-shot forecast for a
    (slice, origin) window."""
    N = WINDOW_DAYS
    window_start, sim_end_idx = window_bounds(slc, origin, N)

    cases_obs = slc["cases"][window_start:sim_end_idx].numpy().astype(np.float64)
    deaths_obs = slc["deaths"][window_start:sim_end_idx].numpy().astype(np.float64)

    c_fc, d_fc = point_forecast(method, model, cases_obs[:N], deaths_obs[:N],
                                max(FORECAST_H))

    # In-window trajectory = observations, then the zero-shot forecast.
    c_pred_full = np.concatenate([cases_obs[:N], c_fc])
    d_pred_full = np.concatenate([deaths_obs[:N], d_fc])
    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_obs, deaths_obs, c_pred_full, d_pred_full, N
    )

    return {
        "config": method,
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        **forecast_metrics,
        f"{method}_model": model_version_string(method),
    }


def write_out(out_dir: Path, metrics: dict) -> None:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
