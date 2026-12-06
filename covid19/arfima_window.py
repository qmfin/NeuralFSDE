"""ARFIMA(p, d, q) baseline for the COVID-19 rolling-origin study
(Appendix C.1), fitted on each window under the protocol of Section 4.2
(60-day window ending at the origin, its last 7 days for inner validation,
forecasts at h = 7 and 14).

Method (per channel, cases and deaths, independent univariate fits):
    1. Work in log space, y = log(max(x, 1e-3)).
    2. Estimate the fractional-differencing order d by local Whittle on the
       levels; if that estimate is >= 0.7 (near or above the stationarity
       boundary), estimate d' on the first differences and use d = 1 + d'.
       The GPH log-periodogram regression replaces local Whittle whenever
       the Whittle optimisation fails. Clamp d to [-0.49, 1.2].
    3. Fractionally difference (y - mean) with truncated binomial weights
       w_0 = 1, w_k = w_{k-1} (k - 1 - d) / k, i.e. (1-B)^d truncated at the
       window start.
    4. Fit ARMA(p, q) with a constant (statsmodels ARIMA(p, 0, q),
       trend='c') to the differenced series. The order is selected from
       {(0,0), (1,0), (0,1), (1,1), (2,1)} by the forecast squared error per
       million on the inner-validation days: fit on the first 53 days (d
       estimated on those days), forecast 7 days, invert the differencing,
       exponentiate.
    5. Refit the chosen order on the whole window (d estimated on all 60
       days), forecast 14 days, invert the differencing, exponentiate.

The forecast continues the observed window, so the in-window trajectory is
the observed series, m(t0) = y(t0), and the persistence-anchored forecast of
``train_freeform_window`` is the ARFIMA forecast itself.

metrics.json records ``arfima_d_method``: for each channel, how d of step 5
is estimated: "lw_levels" or "gph_levels" on the levels; "lw_diff" or
"gph_diff" on the first differences; "lw_levels_boundary" or
"gph_levels_boundary" when the level estimate is >= 0.7 but the estimate on
the differences fails; "default_rw" (d = 1) when every estimate fails.

Deterministic: there is no randomness, so the three seed directories of a
(slice, origin) hold identical numbers. Requires ``statsmodels``.
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import FORECAST_H, INNER_VAL_DAYS, WINDOW_DAYS  # noqa: E402
from train_freeform_window import (  # noqa: E402
    load_slice, persistence_anchored_forecast_metrics, window_bounds,
)

LOG_EPS = 1e-3
D_MIN, D_MAX = -0.49, 1.2
ORDER_GRID = [(0, 0), (1, 0), (0, 1), (1, 1), (2, 1)]


# ---------------------------------------------------------------------------
# Long-memory estimation
# ---------------------------------------------------------------------------
def _periodogram(x):
    n = len(x)
    xc = np.asarray(x, dtype=np.float64) - np.mean(x)
    fx = np.fft.rfft(xc)
    m_max = (n - 1) // 2  # exclude the zero (and even-n Nyquist) frequency
    lam = 2.0 * np.pi * np.arange(1, m_max + 1) / n
    I = np.abs(fx[1:m_max + 1]) ** 2 / (2.0 * np.pi * n)
    return lam, I


def local_whittle_d(x, m, bounds):
    """Local-Whittle estimate of the memory parameter; None if degenerate."""
    lam, I = _periodogram(x)
    m = min(m, len(lam))
    if m < 4:
        return None
    lam, I = lam[:m], I[:m]
    if (not np.all(np.isfinite(I))) or np.all(I <= 0):
        return None
    mean_log_lam = float(np.mean(np.log(lam)))

    def R(d):
        g = float(np.mean(lam ** (2.0 * d) * I))
        if (not np.isfinite(g)) or g <= 0:
            return 1e12
        return math.log(g) - 2.0 * d * mean_log_lam

    res = minimize_scalar(R, bounds=bounds, method="bounded",
                          options={"xatol": 1e-6})
    if (not res.success) or (not np.isfinite(res.x)):
        return None
    return float(res.x)


def gph_d(x, m):
    """GPH log-periodogram regression estimate; None if degenerate."""
    lam, I = _periodogram(x)
    m = min(m, len(lam))
    if m < 4:
        return None
    lam, I = lam[:m], I[:m]
    mask = np.isfinite(I) & (I > 0)
    if mask.sum() < 4:
        return None
    u = -2.0 * np.log(2.0 * np.sin(lam[mask] / 2.0))
    v = np.log(I[mask])
    slope = float(np.polyfit(u, v, 1)[0])
    if not np.isfinite(slope):
        return None
    return slope


def estimate_d(y):
    """Two-stage memory estimate, clamped to [D_MIN, D_MAX].

    Local Whittle on the levels is reliable only in the stationary region; if
    the level estimate is >= 0.7 we difference once and set d = 1 + LW(diff).
    GPH is the fallback whenever the Whittle optimisation degenerates.
    Returns (d_hat, method_string).
    """
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    m = max(6, int(n ** 0.65))

    d_lvl = local_whittle_d(y, m, bounds=(-0.99, 1.0))
    method = "lw_levels"
    if d_lvl is None:
        d_lvl = gph_d(y, m)
        method = "gph_levels"

    if d_lvl is not None and d_lvl < 0.7:
        return float(np.clip(d_lvl, D_MIN, D_MAX)), method

    dy = np.diff(y)
    m1 = max(6, int(len(dy) ** 0.65))
    d_dif = local_whittle_d(dy, m1, bounds=(-1.0, 1.0))
    method_d = "lw_diff"
    if d_dif is None:
        d_dif = gph_d(dy, m1)
        method_d = "gph_diff"
    if d_dif is not None:
        return float(np.clip(1.0 + d_dif, D_MIN, D_MAX)), method_d

    if d_lvl is not None:
        return float(np.clip(d_lvl, D_MIN, D_MAX)), method + "_boundary"
    return 1.0, "default_rw"  # last resort: random-walk memory


# ---------------------------------------------------------------------------
# Fractional differencing (truncated binomial weights)
# ---------------------------------------------------------------------------
def frac_diff_weights(d, K):
    w = np.empty(K + 1, dtype=np.float64)
    w[0] = 1.0
    for k in range(1, K + 1):
        w[k] = w[k - 1] * (k - 1.0 - d) / k
    return w


def frac_diff(u, d):
    """z_t = sum_{k=0}^{t} w_k u_{t-k}  (truncated at the series start)."""
    n = len(u)
    w = frac_diff_weights(d, n - 1)
    z = np.empty(n, dtype=np.float64)
    for t in range(n):
        z[t] = float(np.dot(w[: t + 1], u[t::-1]))
    return z


def frac_diff_invert_forecast(u_hist, z_fc, d):
    """Invert (1-B)^d step by step over the forecast horizon.

    u_t = z_t - sum_{k=1}^{t} w_k u_{t-k}, with the observed u for in-window
    lags and the u already inverted for earlier forecast lags (same truncation
    as the forward transform, so forward and inverse are exactly consistent).
    """
    n = len(u_hist)
    H = len(z_fc)
    w = frac_diff_weights(d, n + H - 1)
    u_ext = np.concatenate([np.asarray(u_hist, dtype=np.float64),
                            np.zeros(H)])
    for h in range(H):
        t = n + h
        u_ext[t] = z_fc[h] - float(np.dot(w[1: t + 1], u_ext[t - 1::-1]))
    return u_ext[n:]


# ---------------------------------------------------------------------------
# ARMA fit / forecast on the fractionally differenced series
# ---------------------------------------------------------------------------
def arma_forecast(z, order, H):
    """Fit ARMA(p, q) with a constant to z and forecast H steps; None if the
    fit fails (the caller then skips the order or falls back)."""
    from statsmodels.tsa.arima.model import ARIMA

    p, q = order
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(z, order=(p, 0, q), trend="c")
            fit = model.fit()
            fc = np.asarray(fit.forecast(steps=H), dtype=np.float64)
        if not np.all(np.isfinite(fc)):
            return None
        return fc
    except Exception:
        return None


def arfima_channel_forecast(y_fit, d, order, H):
    """Log-space window segment -> H-step log-space level forecast."""
    mu = float(np.mean(y_fit))
    u = y_fit - mu
    z = frac_diff(u, d)
    z_fc = arma_forecast(z, order, H)
    if z_fc is None:
        return None
    u_fc = frac_diff_invert_forecast(u, z_fc, d)
    return u_fc + mu


def select_order(y_window, inner_train, inner_val, raw_val_obs):
    """Order with the lowest inner-validation forecast error (the analogue of
    the checkpoint selection of the neural models); ties go to the first
    order in the grid."""
    y_it = y_window[:inner_train]
    d_it, _ = estimate_d(y_it)
    best_order, best_mse = None, float("inf")
    for order in ORDER_GRID:
        y_fc = arfima_channel_forecast(y_it, d_it, order, inner_val)
        if y_fc is None:
            continue
        pred_raw = np.exp(y_fc)
        mse = float(np.mean((pred_raw - raw_val_obs) ** 2))
        if np.isfinite(mse) and mse < best_mse:
            best_mse = mse
            best_order = order
    if best_order is None:  # every fit failed: constant-mean model
        best_order = (0, 0)
    return best_order


# ---------------------------------------------------------------------------
# Per-window fit
# ---------------------------------------------------------------------------
def train_arfima_window(
    slice_path: Path,
    origin: int,
    seed: int,
    out_dir: Path | None = None,
):
    N = WINDOW_DAYS
    slc = load_slice(Path(slice_path))
    window_start, sim_end_idx = window_bounds(slc, origin, N)

    cases_obs = slc["cases"][window_start:sim_end_idx].numpy().astype(np.float64)
    deaths_obs = slc["deaths"][window_start:sim_end_idx].numpy().astype(np.float64)

    print(f"[arfima] {slc['country']}/{slc['tag']} origin={origin} "
          f"window=[{window_start},{origin}] N={N}", flush=True)

    inner_train = N - INNER_VAL_DAYS
    H = max(FORECAST_H)

    channel_out, d_method = {}, {}
    for name, obs in (("cases", cases_obs), ("deaths", deaths_obs)):
        y_window = np.log(np.maximum(obs[:N], LOG_EPS))
        raw_val_obs = obs[inner_train:N]

        order = select_order(y_window, inner_train, INNER_VAL_DAYS, raw_val_obs)

        # Final fit on the whole window, d estimated on all N days.
        d_full, method = estimate_d(y_window)
        y_fc = arfima_channel_forecast(y_window, d_full, order, H)
        if y_fc is None:
            # the chosen order fails on the whole window: constant-mean model
            order = (0, 0)
            y_fc = arfima_channel_forecast(y_window, d_full, order, H)
        if y_fc is None:
            # every fit fails: flat forecast at the last log value
            y_fc = np.full(H, y_window[-1])
        channel_out[name] = np.exp(y_fc)
        d_method[name] = method
        print(f"  {name}: d estimated by {method}, ARMA order "
              f"({order[0]},{order[1]})", flush=True)

    # In-window trajectory = observations, then the forecast.
    c_pred_full = np.concatenate([cases_obs[:N], channel_out["cases"]])
    d_pred_full = np.concatenate([deaths_obs[:N], channel_out["deaths"]])
    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_obs, deaths_obs, c_pred_full, d_pred_full, N
    )

    metrics = {
        "config": "arfima",
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin), "seed": int(seed),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        **forecast_metrics,
        "arfima_d_method": d_method,
    }

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  saved {out_dir}/", flush=True)

    return metrics
