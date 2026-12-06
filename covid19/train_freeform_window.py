"""Rolling-origin calibration of the Neural FSDE and the Neural SDE
(Section 4.2) on one data window.

Model: the Caputo FSDE of Eq. (11) on a free-form latent state X ∈ ℝ³ with
three independent Brownian drivers and the exponential observation map

    cases(t) = exp(X_0(t)),   deaths(t) = exp(X_1(t)),

where X_2 is a hidden state. μ_θ and σ_φ are 3-layer time-invariant MLPs
(3 → 64 → 64 → 3, tanh); σ_φ = 0.5 · tanh(MLP) with a zero-initialised final
layer. X_0 and X_1 start at the logarithms of the window's first
observations; the initial value of X_2 is learnable and starts at 0.

    nfsde : χ = 1/2 + sigmoid(u_χ)/2 learnable, starting at χ = 0.7
    nsde  : χ = 1 (u_χ frozen), the Euler-Maruyama scheme of a Neural SDE

Window: for a forecast origin t0 (a day index of the slice) the window is the
N days ending at t0; its first N - 7 days are the inner-training block and its
last 7 days the inner-validation block. The model is simulated on a daily grid
over the window and the 14 days after it.

Loss: on the inner-training days, the mean squared difference between the
observation averaged over the B simulated paths and the observed series, each
channel divided by the standard deviation of its observations on those days.
Because X_0 and X_1 start at the observed values, this equals the loss on
differences from the window's first day used by ``train_real_window``.

Checkpoint: after every forward pass the same averaged paths are scored on the
inner-validation days (squared error, cases plus deaths); the parameters that
produced the lowest score are restored before forecasting.

Forecast: ŷ(t0 + h) = y(t0) + (m(t0 + h) - m(t0)) for h = 7 and 14, with m the
observation averaged over 128 fresh paths
(``persistence_anchored_forecast_metrics``).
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
sys.path.insert(0, str(CODE_DIR.parent))
sys.path.insert(0, str(CODE_DIR))

from nfsde import adjoint_solve, alpha_to_u, u_to_alpha, TimeInvNet  # noqa: E402

from protocol import FORECAST_H, INNER_VAL_DAYS, WINDOW_DAYS  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LATENT_DIM = 3
# Frozen u_χ of the Neural SDE: sigmoid(40) rounds to 1 in float32 and float64,
# so χ = 1/2 + sigmoid(u_χ)/2 = 1 exactly.
ALPHA_ONE_U = 40.0


def _zero_final_linear(module: nn.Module) -> None:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Linear):
            last = m
    if last is not None:
        with torch.no_grad():
            last.weight.zero_()
            if last.bias is not None:
                last.bias.zero_()


class FreeFormDrift(nn.Module):
    """μ_θ : ℝ^d → ℝ^d."""

    def __init__(self, latent_dim: int, hid: int = 64):
        super().__init__()
        self.net = TimeInvNet(latent_dim, hid, latent_dim)

    def forward(self, t, X):
        return self.net(t, X)


class FreeFormDiffusion(nn.Module):
    """σ_φ : ℝ^d → ℝ^d, max_magnitude · tanh(MLP) with a zero-initialised
    final layer."""

    def __init__(self, latent_dim: int, hid: int = 64,
                 max_magnitude: float = 0.5):
        super().__init__()
        self.net = TimeInvNet(latent_dim, hid, latent_dim)
        _zero_final_linear(self.net)
        self.max_magnitude = max_magnitude

    def forward(self, t, X):
        out = self.net(t, X)
        return torch.tanh(out) * self.max_magnitude


def load_slice(path: Path):
    """A data slice written by ``preprocess.py``."""
    d = np.load(path, allow_pickle=True)
    return {
        "t": torch.tensor(d["t"], dtype=torch.float32),
        "cases": torch.tensor(d["cases_pm"], dtype=torch.float32),
        "deaths": torch.tensor(d["deaths_pm"], dtype=torch.float32),
        "country": str(d["country"]),
        "tag": str(d["tag"]),
        "start_date": str(d["start_date"]),
        "end_date": str(d["end_date"]),
    }


def persistence_anchored_forecast_metrics(
    cases_obs_np, deaths_obs_np, c_pred_full, d_pred_full, N
):
    """Forecast errors at each horizon h in ``protocol.FORECAST_H``.

    The arrays cover the window and the days after it; the window's last day
    (index N-1) is the origin t0, and the forecast is
        ŷ(t0+h) = y(t0) + (m(t0+h) - m(t0)),
    written next to the persistence forecast ŷ(t0+h) = y(t0). Shared by every
    method of the rolling-origin study; for methods whose in-window
    trajectory is the observed series itself, m(t0) = y(t0) and the forecast
    is the method's own forecast.
    """
    persistence_cases = float(cases_obs_np[N - 1])
    persistence_deaths = float(deaths_obs_np[N - 1])
    model_at_origin_cases = float(c_pred_full[N - 1])
    model_at_origin_deaths = float(d_pred_full[N - 1])

    forecast_metrics = {}
    for h in FORECAST_H:
        idx = N + h - 1
        c_obs = float(cases_obs_np[idx]); d_obs = float(deaths_obs_np[idx])
        c_model_h = float(c_pred_full[idx]); d_model_h = float(d_pred_full[idx])
        c_pred_h = persistence_cases + (c_model_h - model_at_origin_cases)
        d_pred_h = persistence_deaths + (d_model_h - model_at_origin_deaths)
        forecast_metrics[f"cases_h{h}_obs"] = c_obs
        forecast_metrics[f"cases_h{h}_pred"] = c_pred_h
        forecast_metrics[f"cases_h{h}_se"] = (c_pred_h - c_obs) ** 2
        forecast_metrics[f"deaths_h{h}_obs"] = d_obs
        forecast_metrics[f"deaths_h{h}_pred"] = d_pred_h
        forecast_metrics[f"deaths_h{h}_se"] = (d_pred_h - d_obs) ** 2
        forecast_metrics[f"persistence_cases_h{h}_pred"] = persistence_cases
        forecast_metrics[f"persistence_cases_h{h}_se"] = (
            (persistence_cases - c_obs) ** 2)
        forecast_metrics[f"persistence_deaths_h{h}_pred"] = persistence_deaths
        forecast_metrics[f"persistence_deaths_h{h}_se"] = (
            (persistence_deaths - d_obs) ** 2)
    return forecast_metrics


def window_bounds(slc: dict, origin: int, N: int) -> tuple[int, int]:
    """(window start, end of the simulated span) as indices of the slice: the
    N-day window ending at ``origin`` and the max(FORECAST_H) days after it."""
    window_start = origin - N + 1
    sim_end_idx = window_start + N + max(FORECAST_H)
    if window_start < 0:
        raise ValueError(f"window_start={window_start} < 0; need origin >= N-1")
    if sim_end_idx > len(slc["t"]):
        raise ValueError(f"the slice has {len(slc['t'])} days; origin {origin} "
                         f"needs {sim_end_idx}")
    return window_start, sim_end_idx


def train_freeform_window(
    config: str,
    slice_path: Path,
    origin: int,
    seed: int,
    N: int = WINDOW_DAYS,
    out_dir: Path | None = None,
    hidden_dim: int = 64,
    epochs: int = 400,
    B_paths: int = 32,
    B_eval: int = 128,
    lr_net: float = 1e-3,
    lr_alpha: float = 5e-3,
    lr_ic: float = 5e-2,
    grad_clip: float = 1.0,
    weight_decay: float = 1e-3,
    freeze_sigma_steps: int = 200,
    alpha_init: float = 0.7,
    log_every: int = 100,
):
    if config not in {"nfsde", "nsde"}:
        raise ValueError(f"config must be 'nfsde' or 'nsde'; got {config!r}")

    torch.manual_seed(seed); np.random.seed(seed)

    slc = load_slice(slice_path)
    window_start, sim_end_idx = window_bounds(slc, origin, N)
    sim_len = sim_end_idx - window_start

    print(f"[{config}] {slc['country']}/{slc['tag']} origin={origin} "
          f"window=[{window_start},{origin}] N={N} seed={seed}", flush=True)

    cases_window = slc["cases"][window_start:sim_end_idx].to(DEVICE)
    deaths_window = slc["deaths"][window_start:sim_end_idx].to(DEVICE)

    inner_train = N - INNER_VAL_DAYS
    cases_train = cases_window[:inner_train]
    deaths_train = deaths_window[:inner_train]
    cases_iv = cases_window[inner_train:N]
    deaths_iv = deaths_window[inner_train:N]

    cs = cases_train.std() + 1e-3
    ds = deaths_train.std() + 1e-3

    cases0 = float(cases_window[0].item())
    deaths0 = float(deaths_window[0].item())
    log_x0_anchor = torch.tensor(
        [math.log(max(cases0, 1e-3)), math.log(max(deaths0, 1e-3))],
        dtype=torch.float32, device=DEVICE,
    )
    log_x0_hidden = nn.Parameter(
        torch.zeros(LATENT_DIM - 2, dtype=torch.float32, device=DEVICE)
    )

    mu_net = FreeFormDrift(LATENT_DIM, hid=hidden_dim).to(DEVICE)
    sig_net = FreeFormDiffusion(LATENT_DIM, hid=hidden_dim).to(DEVICE)

    alpha_learnable = config == "nfsde"
    if alpha_learnable:
        u_alpha = torch.tensor(alpha_to_u(alpha_init), device=DEVICE,
                               requires_grad=True)
    else:
        u_alpha = torch.tensor(ALPHA_ONE_U, device=DEVICE)

    drift_params = list(mu_net.parameters())
    sigma_params = list(sig_net.parameters())
    pg = [
        {"params": drift_params, "lr": lr_net, "weight_decay": weight_decay},
        {"params": sigma_params, "lr": lr_net, "weight_decay": weight_decay},
        {"params": [log_x0_hidden], "lr": lr_ic},
    ]
    if alpha_learnable:
        pg.append({"params": [u_alpha], "lr": lr_alpha})
    optim = torch.optim.Adam(pg)
    all_params = (drift_params + sigma_params + [log_x0_hidden]
                  + ([u_alpha] if alpha_learnable else []))

    Nsteps = sim_len - 1
    t_grid = torch.linspace(0, float(Nsteps), sim_len, device=DEVICE)
    h_step = torch.tensor(1.0, device=DEVICE)

    best_val = float("inf"); best_state = None

    # The diffusion network is frozen (learning rate 0) for the first steps.
    sigma_frozen = freeze_sigma_steps > 0
    if sigma_frozen:
        optim.param_groups[1]["lr"] = 0.0

    t0 = time.time()
    for step in range(epochs):
        if sigma_frozen and step >= freeze_sigma_steps:
            optim.param_groups[1]["lr"] = lr_net
            sigma_frozen = False

        x0_full = torch.cat([log_x0_anchor, log_x0_hidden])
        x0 = x0_full.unsqueeze(0).expand(B_paths, LATENT_DIM).contiguous()

        Z = torch.randn(B_paths, Nsteps, LATENT_DIM, device=DEVICE)
        Y = adjoint_solve(mu_net, sig_net, t_grid, h_step, x0, Z, u_alpha)

        c_pred = torch.exp(Y[..., 0]).mean(0)
        d_pred = torch.exp(Y[..., 1]).mean(0)

        L_c = ((c_pred[:inner_train] - cases_train) / cs).pow(2).mean()
        L_d = ((d_pred[:inner_train] - deaths_train) / ds).pow(2).mean()
        loss = L_c + L_d

        if not torch.isfinite(loss):
            continue

        # Score the parameters of this forward pass on the inner-validation
        # days and keep them if they are the best so far.
        with torch.no_grad():
            val_c = ((c_pred[inner_train:N] - cases_iv) ** 2).mean().item()
            val_d = ((d_pred[inner_train:N] - deaths_iv) ** 2).mean().item()
            val_mse = val_c + val_d
        if val_mse < best_val and not math.isnan(val_mse):
            best_val = val_mse
            best_state = {
                "mu_state": {k: v.detach().clone()
                             for k, v in mu_net.state_dict().items()},
                "sig_state": {k: v.detach().clone()
                              for k, v in sig_net.state_dict().items()},
                "u_alpha": u_alpha.detach().clone(),
                "log_x0_hidden": log_x0_hidden.detach().clone(),
            }

        optim.zero_grad(); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in all_params):
            optim.zero_grad()
            continue
        if grad_clip > 0:
            params_to_clip = (drift_params
                              + ([] if sigma_frozen else sigma_params)
                              + [log_x0_hidden]
                              + ([u_alpha] if alpha_learnable else []))
            torch.nn.utils.clip_grad_norm_(params_to_clip, grad_clip)
        optim.step()

        if (step + 1) % log_every == 0:
            print(f"    step {step+1:4d} | loss={loss.item():.4f} | "
                  f"val_mse={val_mse:.4f} | χ={u_to_alpha(u_alpha).item():.3f} | "
                  f"{time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        mu_net.load_state_dict(best_state["mu_state"])
        sig_net.load_state_dict(best_state["sig_state"])
        u_eval = best_state["u_alpha"]
        log_x0_hidden_eval = best_state["log_x0_hidden"]
    else:
        u_eval = u_alpha.detach()
        log_x0_hidden_eval = log_x0_hidden.detach()

    with torch.no_grad():
        x0_full_eval = torch.cat([log_x0_anchor, log_x0_hidden_eval])
        x0_eval = x0_full_eval.unsqueeze(0).expand(B_eval, LATENT_DIM).contiguous()
        Z_eval = torch.randn(B_eval, Nsteps, LATENT_DIM, device=DEVICE)
        Y_eval = adjoint_solve(mu_net, sig_net, t_grid, h_step, x0_eval,
                               Z_eval, u_eval)
        # Paths that diverge to a non-finite value are left out of the mean
        # while at least 8 finite paths remain.
        finite_paths = torch.isfinite(Y_eval).all(dim=(1, 2))
        if finite_paths.sum().item() >= 8:
            Y_eval = Y_eval[finite_paths]
        c_pred_full = torch.exp(Y_eval[..., 0]).mean(0).cpu().numpy()
        d_pred_full = torch.exp(Y_eval[..., 1]).mean(0).cpu().numpy()

    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_window.cpu().numpy(), deaths_window.cpu().numpy(),
        c_pred_full, d_pred_full, N,
    )

    metrics = {
        "config": config,
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin), "seed": int(seed),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        "alpha_best": float(u_to_alpha(u_eval).item()),
        **forecast_metrics,
    }

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  saved {out_dir}/", flush=True)

    return metrics
