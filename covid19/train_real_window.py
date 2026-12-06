"""Rolling-origin calibration of the Parametric FSDE (Section 4.2) on one data
window.

Model: Bonyah's stochastic fractional model on the five-compartment state
X = (S_c, E, I, A, T) in per-million units, with the compartmental drift of
their Eq. (7) and its 10 learnable rate scalars, the Atangana-Seda diffusion
of their Eq. (9) with 10 learnable noise intensities Λ, and a learnable
fractional order χ = 1/2 + sigmoid(u_χ)/2 starting at 0.7. Observations per
million per day follow Bonyah's observation map

    cases  = β · S_c · (I + θ1·T + θ2·A),
    deaths = μ · (I + A + T).

Initialisation (``make_real_init``): with β = 10⁻⁷ and S_c = 9.99×10⁵, E, I,
A, T are a common multiple of (10², 10², 10², 10) such that the cases map
gives the window's first observed cases, μ is such that the deaths map gives
the first observed deaths, and Π = 9.99×10⁵·μ; the other rate scalars take
the values of REAL_INIT. The rate scalars are then multiplied by
exp(0.15·z), z standard normal. The simulation starts from S_c = 10⁶ and
learnable log(E, I, A, T). The Λ act on X / (10⁶, 10³, 10³, 10², 10²), start
at (Λ_{j,1}, Λ_{j,2}) = (0.02, 0), and the diffusion of each compartment is
bounded by 0.5 times its reference magnitude through a tanh.

Window: for a forecast origin t0 (a day index of the slice) the window is the
N days ending at t0; its first N - 7 days are the inner-training block and its
last 7 days the inner-validation block. The model is simulated on a daily grid
over the window and the 14 days after it.

Loss: with w0 the window's first day, m(t) the observation averaged over the
B simulated paths and y(t) the observed series, the mean over the
inner-training days of [(m(t) - m(w0)) - (y(t) - y(w0))]² / s², summed over
the two channels, where s is the standard deviation of y on those days; plus
0.01 · |log(E, I, A, T)(w0) - its initial value|².

Checkpoint: after every forward pass the same differences are scored on the
inner-validation days (squared error, cases plus deaths); the parameters that
produced the lowest score are restored before forecasting.

Forecast: ŷ(t0 + h) = y(t0) + (m(t0 + h) - m(t0)) for h = 7 and 14, with m the
observation averaged over 128 fresh paths
(``train_freeform_window.persistence_anchored_forecast_metrics``).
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

from nfsde import adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402

from model import CovidParams, SC_IDX, I_IDX, A_IDX, T_IDX, DIM, K_NOISE  # noqa: E402
from bonyah_configs import make_parametric_drift, make_structured_diffusion  # noqa: E402
from protocol import FORECAST_H, INNER_VAL_DAYS, WINDOW_DAYS  # noqa: E402
from train_freeform_window import (  # noqa: E402
    load_slice, persistence_anchored_forecast_metrics, window_bounds,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Starting rate scalars (per-million population, per day) before the
# window-specific adjustment of ``make_real_init``.
REAL_INIT = CovidParams(
    Pi=5e3, beta=1e-7, mu=5e-3,
    theta1=0.5, theta2=0.5,
    sigma=0.1, alpha_T=0.1,
    nu1=0.05, nu2=5e-3,
    rho=0.6,
)

# Baseline (S_c, E, I, A, T) magnitudes at the per-million scale.
_BASE_X0 = (9.99e5, 1e2, 1e2, 1e2, 1e1)


def make_real_init(cases0: float, deaths0: float
                   ) -> tuple[CovidParams, tuple[float, ...]]:
    """(CovidParams, x0) such that the observation map at x0 gives the
    window's first observed cases ``cases0`` and deaths ``deaths0``.

    β is held at REAL_INIT.beta; (E, I, A, T) of _BASE_X0 are scaled by a
    common factor k so that the cases channel matches; μ is chosen so that
    the deaths channel matches at the scaled state; Π = μ · S_c keeps the
    disease-free equilibrium Π/μ of S_c at the S_c of _BASE_X0.
    """
    Sc, E, I, A, T = _BASE_X0
    th1 = REAL_INIT.theta1; th2 = REAL_INIT.theta2
    m_base = I + A + T
    cases_kernel_base = Sc * (I + th1 * T + th2 * A)
    target_cases_at_baseline = REAL_INIT.beta * cases_kernel_base

    k_state = max(cases0 / max(target_cases_at_baseline, 1e-9), 1e-6)
    mu_init = deaths0 / max(k_state * m_base, 1e-9)
    Pi_init = mu_init * Sc

    x0 = (Sc, E * k_state, I * k_state, A * k_state, T * k_state)
    init = CovidParams(
        Pi=Pi_init, beta=REAL_INIT.beta, mu=mu_init,
        theta1=REAL_INIT.theta1, theta2=REAL_INIT.theta2,
        sigma=REAL_INIT.sigma, alpha_T=REAL_INIT.alpha_T,
        nu1=REAL_INIT.nu1, nu2=REAL_INIT.nu2,
        rho=REAL_INIT.rho,
    )
    return init, x0


def observation(X: torch.Tensor, drift: nn.Module) -> torch.Tensor:
    """Bonyah's observation map: (..., 2) tensor [cases, deaths] per million
    per day, with β, μ, θ1, θ2 taken from the parametric drift."""
    p = drift.params()
    beta = p[1]; mu = p[2]; th1 = p[3]; th2 = p[4]
    cases = beta * X[..., SC_IDX] * (
        X[..., I_IDX] + th1 * X[..., T_IDX] + th2 * X[..., A_IDX]
    )
    deaths = mu * (X[..., I_IDX] + X[..., A_IDX] + X[..., T_IDX])
    return torch.stack([cases, deaths], dim=-1)


def train_real_window(
    slice_path: Path,
    origin: int,
    seed: int,
    N: int = WINDOW_DAYS,
    out_dir: Path | None = None,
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
    perturb: float = 0.15,
    Lambda_init: float = 0.02,
    lambda_ic: float = 1e-2,
    log_every: int = 100,
):
    torch.manual_seed(seed); np.random.seed(seed)

    slc = load_slice(slice_path)
    window_start, sim_end_idx = window_bounds(slc, origin, N)
    sim_len = sim_end_idx - window_start

    print(f"[parametric_fsde] {slc['country']}/{slc['tag']} origin={origin} "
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

    seed_init, seed_x0 = make_real_init(float(cases_window[0].item()),
                                        float(deaths_window[0].item()))

    # Learnable initial magnitudes log(E0, I0, A0, T0); S_c0 fixed at 10⁶.
    log_eiat0_seed = torch.tensor(
        [math.log(max(seed_x0[1], 1e-3)),
         math.log(max(seed_x0[2], 1e-3)),
         math.log(max(seed_x0[3], 1e-3)),
         math.log(max(seed_x0[4], 1e-3))],
        dtype=torch.float32, device=DEVICE,
    )
    log_eiat0 = nn.Parameter(log_eiat0_seed.clone())
    S_c0 = torch.tensor(1e6, dtype=torch.float32, device=DEVICE)

    state_scale = torch.tensor([1e6, 1e3, 1e3, 1e2, 1e2], device=DEVICE)
    mu_net = make_parametric_drift(seed_init, perturb=perturb, seed=seed).to(DEVICE)
    sig_net = make_structured_diffusion(
        Lambda_init, state_ref=state_scale, zero_additive=True,
        max_magnitude=0.5,
    ).to(DEVICE)
    u_alpha = torch.tensor(alpha_to_u(alpha_init), device=DEVICE,
                           requires_grad=True)

    drift_params = list(mu_net.parameters())
    sigma_params = list(sig_net.parameters())
    pg = [
        {"params": drift_params, "lr": lr_net, "weight_decay": weight_decay},
        {"params": sigma_params, "lr": lr_net, "weight_decay": weight_decay},
        {"params": [log_eiat0], "lr": lr_ic},
        {"params": [u_alpha], "lr": lr_alpha},
    ]
    optim = torch.optim.Adam(pg)
    all_params = drift_params + sigma_params + [log_eiat0, u_alpha]

    Nsteps = sim_len - 1
    t_grid = torch.linspace(0, float(Nsteps), sim_len, device=DEVICE)
    h_step = torch.tensor(1.0, device=DEVICE)

    best_val = float("inf"); best_state = None

    # The diffusion (the Λ) is frozen (learning rate 0) for the first steps.
    sigma_frozen = freeze_sigma_steps > 0
    if sigma_frozen:
        optim.param_groups[1]["lr"] = 0.0

    t0 = time.time()
    for step in range(epochs):
        if sigma_frozen and step >= freeze_sigma_steps:
            optim.param_groups[1]["lr"] = lr_net
            sigma_frozen = False

        eiat0 = torch.exp(log_eiat0)
        x0_single = torch.cat([S_c0.unsqueeze(0), eiat0])
        x0 = x0_single.unsqueeze(0).expand(B_paths, DIM).contiguous()

        Z = torch.randn(B_paths, Nsteps, K_NOISE, device=DEVICE)
        Y = adjoint_solve(mu_net, sig_net, t_grid, h_step, x0, Z, u_alpha)
        y_mean = observation(Y, mu_net).mean(0)
        c_pred = y_mean[:, 0]; d_pred = y_mean[:, 1]

        # Loss on differences from the window's first day.
        c_ref_pred = c_pred[0]; d_ref_pred = d_pred[0]
        c_obs_ref = cases_window[0]; d_obs_ref = deaths_window[0]
        L_c = (((c_pred[:inner_train] - c_ref_pred)
                - (cases_train - c_obs_ref)) / cs).pow(2).mean()
        L_d = (((d_pred[:inner_train] - d_ref_pred)
                - (deaths_train - d_obs_ref)) / ds).pow(2).mean()
        L_ic = ((log_eiat0 - log_eiat0_seed) ** 2).sum()
        loss = L_c + L_d + lambda_ic * L_ic

        if not torch.isfinite(loss):
            continue

        # Score the parameters of this forward pass on the inner-validation
        # days and keep them if they are the best so far.
        with torch.no_grad():
            val_c = (((c_pred[inner_train:N] - c_ref_pred)
                      - (cases_iv - c_obs_ref)) ** 2).mean().item()
            val_d = (((d_pred[inner_train:N] - d_ref_pred)
                      - (deaths_iv - d_obs_ref)) ** 2).mean().item()
            val_mse = val_c + val_d
        if val_mse < best_val and not math.isnan(val_mse):
            best_val = val_mse
            best_state = {
                "mu_state": {k: v.detach().clone()
                             for k, v in mu_net.state_dict().items()},
                "sig_state": {k: v.detach().clone()
                              for k, v in sig_net.state_dict().items()},
                "u_alpha": u_alpha.detach().clone(),
                "log_eiat0": log_eiat0.detach().clone(),
            }

        optim.zero_grad(); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in all_params):
            optim.zero_grad()
            continue
        if grad_clip > 0:
            params_to_clip = (drift_params
                              + ([] if sigma_frozen else sigma_params)
                              + [log_eiat0, u_alpha])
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
        log_eiat0_eval = best_state["log_eiat0"]
    else:
        u_eval = u_alpha.detach()
        log_eiat0_eval = log_eiat0.detach()

    with torch.no_grad():
        eiat0 = torch.exp(log_eiat0_eval)
        x0_eval_single = torch.cat([S_c0.unsqueeze(0), eiat0])
        x0_eval = x0_eval_single.unsqueeze(0).expand(B_eval, DIM).contiguous()
        Z_eval = torch.randn(B_eval, Nsteps, K_NOISE, device=DEVICE)
        Y_eval = adjoint_solve(mu_net, sig_net, t_grid, h_step, x0_eval,
                               Z_eval, u_eval)
        y_eval = observation(Y_eval, mu_net)
        # Paths that diverge to a non-finite value are left out of the mean
        # while at least 8 finite paths remain.
        finite_paths = torch.isfinite(y_eval).all(dim=(1, 2))
        if finite_paths.sum().item() >= 8:
            y_eval = y_eval[finite_paths]
        y_mean = y_eval.mean(0).cpu().numpy()

    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_window.cpu().numpy(), deaths_window.cpu().numpy(),
        y_mean[:, 0], y_mean[:, 1], N,
    )

    metrics = {
        "config": "parametric_fsde",
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin), "seed": int(seed),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        "alpha_best": float(u_to_alpha(u_eval).item()),
        **forecast_metrics,
        "params_recovered": mu_net.named_param_dict(),
        "lambdas_recovered": sig_net.named_param_dict(),
    }

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  saved {out_dir}/", flush=True)

    return metrics
