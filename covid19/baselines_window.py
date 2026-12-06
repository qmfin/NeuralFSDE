"""Sequence-model baselines for the COVID-19 rolling-origin study
(Appendix C.1): LSTM, causal Transformer and Neural CDE, trained on each
window under the protocol of Section 4.2.

    lstm        : 1-layer LSTM (hidden width 64) on (log cases, log deaths),
                  one-step-ahead teacher-forced training, autoregressive
                  forecast.
    transformer : causal Transformer encoder (width 32, 2 layers, 2 heads,
                  feed-forward width 64, learned positional embedding), the
                  same training and forecast.
    ncde        : Neural CDE (latent dimension 16, hidden width 32) driven by
                  the piecewise-linear control X(t) = (t, log cases,
                  log deaths) on the window grid, z' = f_θ(z) dX/dt, Euler
                  with 2 substeps per day. A CDE needs control values beyond
                  the window to extrapolate, so the CDE encodes the observed
                  window into z(t0), a latent ODE z' = g_θ(z) (same Euler
                  substeps) continues it over the horizon, and a
                  zero-initialised linear readout gives daily increments of
                  the log channels.

Common to the three:
    - The channels are log(max(y, 1e-3)), standardised with the mean and
      standard deviation of the inner-training days (the first N - 7 days of
      the window); no gradient sees the inner-validation days or the horizon.
    - Residual one-step head ẑ[t+1] = z[t] + head(state_t), zero-initialised
      so that every model starts at the persistence forecast.
    - 400 Adam steps on the one-step-ahead MSE of the standardised logs,
      learning rates 1e-2 (LSTM), 3e-3 (Transformer, Neural CDE), gradient
      clip 1.
    - Checkpoint: after every step the model is rolled out autoregressively
      over the 7 inner-validation days (conditioning on the earlier days) and
      scored by the squared error per million, cases plus deaths; the best
      parameters are restored before forecasting.
    - Forecast: conditioned on the whole window, roll out 14 days. The
      in-window trajectory is the observed series, so m(t0) = y(t0) and the
      persistence-anchored forecast of ``train_freeform_window`` is the
      autoregressive forecast.
    - CPU with one intra-op thread; deterministic given the seed.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import FORECAST_H, INNER_VAL_DAYS, WINDOW_DAYS  # noqa: E402
from train_freeform_window import (  # noqa: E402
    load_slice, persistence_anchored_forecast_metrics, window_bounds,
)

DEVICE = torch.device("cpu")

CONFIGS = ["lstm", "transformer", "ncde"]
DEFAULT_LR = {"lstm": 1e-2, "transformer": 3e-3, "ncde": 3e-3}


def zero_linear(layer: nn.Linear) -> nn.Linear:
    with torch.no_grad():
        layer.weight.zero_()
        if layer.bias is not None:
            layer.bias.zero_()
    return layer


class LSTMBaseline(nn.Module):
    """Residual one-step LSTM: ẑ[t+1] = z[t] + head(h_t)."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(2, hidden_dim, num_layers=num_layers,
                            batch_first=True)
        self.head = zero_linear(nn.Linear(hidden_dim, 2))

    def one_step_preds(self, z: torch.Tensor) -> torch.Tensor:
        """z: (L, 2) -> predictions of z[1:] from causal prefixes, (L-1, 2)."""
        out, _ = self.lstm(z[:-1].unsqueeze(0))
        return z[:-1] + self.head(out[0])

    def rollout(self, z_hist: torch.Tensor, k: int) -> torch.Tensor:
        """Condition on observed z_hist (L, 2), roll k steps autoregressively."""
        out, state = self.lstm(z_hist.unsqueeze(0))
        cur = z_hist[-1] + self.head(out[0, -1])
        preds = [cur]
        for _ in range(k - 1):
            out, state = self.lstm(cur.view(1, 1, 2), state)
            cur = cur + self.head(out[0, -1])
            preds.append(cur)
        return torch.stack(preds)


class TransformerBaseline(nn.Module):
    """Causal encoder with a residual one-step head and learned positions."""

    def __init__(self, d_model: int = 32, nhead: int = 2, num_layers: int = 2,
                 dim_ff: int = 64, max_len: int = 128):
        super().__init__()
        self.inp = nn.Linear(2, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = zero_linear(nn.Linear(d_model, 2))

    def _causal(self, L: int) -> torch.Tensor:
        return torch.triu(
            torch.full((L, L), float("-inf"), device=DEVICE), diagonal=1
        )

    def _forward_seq(self, z: torch.Tensor) -> torch.Tensor:
        L = z.shape[0]
        h = self.inp(z) + self.pos(torch.arange(L, device=DEVICE))
        return self.enc(h.unsqueeze(0), mask=self._causal(L))[0]

    def one_step_preds(self, z: torch.Tensor) -> torch.Tensor:
        h = self._forward_seq(z[:-1])
        return z[:-1] + self.head(h)

    def rollout(self, z_hist: torch.Tensor, k: int) -> torch.Tensor:
        seq = z_hist
        preds = []
        for _ in range(k):
            h = self._forward_seq(seq)
            nxt = seq[-1] + self.head(h[-1])
            preds.append(nxt)
            seq = torch.cat([seq, nxt.unsqueeze(0)], dim=0)
        return torch.stack(preds)


class NCDEBaseline(nn.Module):
    """Neural CDE encoder and latent-ODE decoder.

    Encoder: piecewise-linear control X(t) = (t/t_scale, z1, z2), latent
    z' = f_θ(z) dX/dt, Euler with n_sub substeps per day. Decoder:
    z' = g_θ(z) (no control needed beyond the window), same substepping;
    zero-initialised linear readout of daily increments of the log channels.
    """

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 32,
                 n_sub: int = 2, t_scale: float = 59.0,
                 field_gain: float = 0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_sub = n_sub
        self.t_scale = t_scale
        self.field_gain = field_gain
        self.init_map = nn.Linear(3, latent_dim)
        self.f1 = nn.Linear(latent_dim, hidden_dim)
        self.f2 = nn.Linear(hidden_dim, latent_dim * 3)
        self.g1 = nn.Linear(latent_dim, hidden_dim)
        self.g2 = nn.Linear(hidden_dim, latent_dim)
        self.readout = zero_linear(nn.Linear(latent_dim, 2))

    def _f(self, z: torch.Tensor) -> torch.Tensor:
        out = torch.tanh(self.f2(torch.tanh(self.f1(z)))) * self.field_gain
        return out.view(self.latent_dim, 3)

    def _g(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.g2(torch.tanh(self.g1(z)))) * self.field_gain

    def encode(self, z_seq: torch.Tensor) -> torch.Tensor:
        """z_seq: (L, 2) observed normalised logs -> latents (L, latent_dim).

        The latent at index i depends on control values at indices <= i only.
        """
        L = z_seq.shape[0]
        t = (torch.arange(L, dtype=torch.float32, device=DEVICE)
             / self.t_scale).unsqueeze(1)
        X = torch.cat([t, z_seq], dim=1)  # (L, 3)
        z = self.init_map(X[0])
        lat = [z]
        for i in range(L - 1):
            dX = X[i + 1] - X[i]
            for _ in range(self.n_sub):
                z = z + (self._f(z) @ dX) / self.n_sub
            lat.append(z)
        return torch.stack(lat)

    def decode_step(self, z: torch.Tensor) -> torch.Tensor:
        for _ in range(self.n_sub):
            z = z + self._g(z) / self.n_sub
        return z

    def one_step_preds(self, z_seq: torch.Tensor) -> torch.Tensor:
        lat = self.encode(z_seq[:-1])           # (L-1, m), causal
        zdec = torch.stack([self.decode_step(lat[i])
                            for i in range(lat.shape[0])])
        return z_seq[:-1] + self.readout(zdec)

    def rollout(self, z_hist: torch.Tensor, k: int) -> torch.Tensor:
        lat = self.encode(z_hist)
        z = lat[-1]
        cur = z_hist[-1]
        preds = []
        for _ in range(k):
            z = self.decode_step(z)
            cur = cur + self.readout(z)
            preds.append(cur)
        return torch.stack(preds)


def train_baseline_window(
    config: str,
    slice_path: Path,
    origin: int,
    seed: int,
    out_dir: Path | None = None,
    epochs: int = 400,
    lr: float | None = None,
    grad_clip: float = 1.0,
    hidden_dim: int = 64,
    d_model: int = 32,
    nhead: int = 2,
    num_layers_tf: int = 2,
    latent_dim: int = 16,
    ncde_hidden: int = 32,
    n_sub: int = 2,
    log_every: int = 100,
):
    """Train one baseline on one rolling-origin window. ``lr=None`` selects
    the learning rate of the configuration (LSTM 1e-2, Transformer and
    Neural CDE 3e-3)."""
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}; got {config!r}")
    N = WINDOW_DAYS
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)

    slc = load_slice(Path(slice_path))
    window_start, sim_end_idx = window_bounds(slc, origin, N)
    lr = lr if lr is not None else DEFAULT_LR[config]
    print(f"[{config}] {slc['country']}/{slc['tag']} origin={origin} "
          f"window=[{window_start},{origin}] N={N} seed={seed}", flush=True)

    cases_window = slc["cases"][window_start:sim_end_idx].numpy().astype(np.float64)
    deaths_window = slc["deaths"][window_start:sim_end_idx].numpy().astype(np.float64)

    # Log channels; the days after the window enter only the forecast errors.
    logs = np.stack(
        [np.log(np.maximum(cases_window, 1e-3)),
         np.log(np.maximum(deaths_window, 1e-3))], axis=1
    )

    inner_train = N - INNER_VAL_DAYS
    mu = logs[:inner_train].mean(axis=0)
    sd = logs[:inner_train].std(axis=0) + 1e-3

    z_all = torch.tensor((logs - mu) / sd, dtype=torch.float32, device=DEVICE)
    z_window = z_all[:N]                      # observed window
    z_it = z_window[:inner_train]             # inner-training days

    cases_iv = torch.tensor(cases_window[inner_train:N], dtype=torch.float64)
    deaths_iv = torch.tensor(deaths_window[inner_train:N], dtype=torch.float64)

    mu_t = torch.tensor(mu, dtype=torch.float32)
    sd_t = torch.tensor(sd, dtype=torch.float32)

    def to_original(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.exp(z * sd_t + mu_t)
        return y[..., 0], y[..., 1]

    if config == "lstm":
        model = LSTMBaseline(hidden_dim=hidden_dim)
    elif config == "transformer":
        model = TransformerBaseline(d_model=d_model, nhead=nhead,
                                    num_layers=num_layers_tf)
    else:
        model = NCDEBaseline(latent_dim=latent_dim, hidden_dim=ncde_hidden,
                             n_sub=n_sub)
    model = model.to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = float("inf"); best_state = None

    t0 = time.time()
    for step in range(epochs):
        model.train()
        preds = model.one_step_preds(z_it)          # (inner_train-1, 2)
        loss = ((preds - z_it[1:]) ** 2).mean()

        optim.zero_grad(); loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()

        # Score the updated parameters on the inner-validation days.
        model.eval()
        with torch.no_grad():
            c_v, d_v = to_original(model.rollout(z_it, INNER_VAL_DAYS))
            val_mse = (
                ((c_v.double() - cases_iv) ** 2).mean().item()
                + ((d_v.double() - deaths_iv) ** 2).mean().item()
            )
        if val_mse < best_val and not math.isnan(val_mse):
            best_val = val_mse
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

        if (step + 1) % log_every == 0:
            print(f"    step {step+1:4d} | loss={loss.item():.5f} | "
                  f"val_mse={val_mse:.4f} | {time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Forecast: condition on the whole window, roll out the longest horizon.
    with torch.no_grad():
        c_roll, d_roll = to_original(model.rollout(z_window, max(FORECAST_H)))
        c_roll = c_roll.numpy().astype(np.float64)
        d_roll = d_roll.numpy().astype(np.float64)

    # In-window trajectory = observations, then the autoregressive forecast.
    c_pred_full = np.concatenate([cases_window[:N], c_roll])
    d_pred_full = np.concatenate([deaths_window[:N], d_roll])
    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_window, deaths_window, c_pred_full, d_pred_full, N
    )

    metrics = {
        "config": config,
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin), "seed": int(seed),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        **forecast_metrics,
    }

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  saved {out_dir}/", flush=True)

    return metrics
