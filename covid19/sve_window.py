"""Neural stochastic Volterra equation (Neural SVE) baseline for the COVID-19
rolling-origin study (Appendix C.1).

The Caputo Neural FSDE is the special case of the SVE class whose two memory
kernels are the power law (t-s)^(χ-1)/Γ(χ) with one scalar χ. Here both
kernels are learnable: g_μ and g_σ are MLPs of the normalised lag with two
hidden layers of width 32. Everything else is the Neural FSDE of
``train_freeform_window``: the same μ_θ and σ_φ networks, exponential
observation map, initial state with a learnable hidden coordinate, window,
loss, inner-validation checkpoint, persistence-anchored forecast, settings
and seeds.

SVE forward (Euler-Maruyama, direct autograd), on the daily grid of the
Neural FSDE with step h = 1 and lags m = 0..Nsteps-1:

    Y[j+1] = x0 + sum_{k<=j} W_μ[j-k] μ_θ(Y_k) + sum_{k<=j} W_σ[j-k] σ_φ(Y_k) Z_k
    W_μ[m] = h   · g_μ((m+1)/Nsteps),   W_σ[m] = h^½ · g_σ((m+1)/Nsteps),

with g = softplus(MLP) >= 0. This is the forward recurrence of
``nfsde.FSDEAdjoint`` with the power-law weights replaced by W_μ and W_σ;
``--check`` feeds it the Caputo weights and confirms that it reproduces the
Caputo solver.

Kernel initialisation: default MLP weights with the final layer scaled by 0.3
and its bias set so that g starts near softplus(-0.4328) = 0.5, a smooth,
positive, nearly flat kernel rather than the power law. The kernels learn at
rate 1e-3; g_σ is frozen together with σ_φ during the first 200 steps, while
g_μ learns from the first step with μ_θ.

Output: metrics.json with the forecast errors and ``sve_kernel_summary``: the
learned drift kernel g_μ at lag 0 and at the longest lag of the grid
(72 days), and whether g_μ is non-increasing over all lags.

Runs on CPU with two intra-op threads.

    python sve_window.py --check
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR.parent))
sys.path.insert(0, str(CODE_DIR))

from nfsde import adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402
from protocol import FORECAST_H, INNER_VAL_DAYS, WINDOW_DAYS  # noqa: E402
from train_freeform_window import (  # noqa: E402
    FreeFormDiffusion, FreeFormDrift, LATENT_DIM, load_slice,
    persistence_anchored_forecast_metrics, window_bounds,
)

DEVICE = torch.device("cpu")
N_THREADS = 2


class KernelNet(nn.Module):
    """Memory kernel g(u) = softplus(MLP(u)) >= 0 of the normalised lag
    u = (m+1)/Nsteps; starts nearly flat at softplus(init_bias)."""

    def __init__(self, hid: int = 32, init_bias: float = -0.4328):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, 1),
        )
        with torch.no_grad():
            self.net[-1].weight.mul_(0.3)
            self.net[-1].bias.fill_(init_bias)

    def forward(self, u):  # u: (Nsteps, 1)
        return F.softplus(self.net(u)).squeeze(-1)  # (Nsteps,)


def kernel_weights(g_mu: KernelNet, g_sig: KernelNet, Nsteps: int,
                   h: float, device):
    """Discrete weights for lags m = 0..Nsteps-1:
    W_μ = h · g_μ(u) (drift), W_σ = h^½ · g_σ(u) (diffusion).
    Returns (W_mu, W_sig, g_mu(u))."""
    m = torch.arange(Nsteps, dtype=torch.float32, device=device)
    u = ((m + 1.0) / float(Nsteps)).view(-1, 1)
    k_mu = g_mu(u)
    k_sig = g_sig(u)
    W_mu = (h ** 1.0) * k_mu
    W_sig = (h ** 0.5) * k_sig
    return W_mu, W_sig, k_mu


def sve_solve(mu_net, sig_net, W_mu, W_sig, t, x0, Z):
    """Euler-Maruyama SVE forward with precomputed discrete kernel weights.

    Direct autograd: the O(N²) forward graph is retained (cheap at the COVID
    grid size). Same recurrence as the forward pass of nfsde.FSDEAdjoint.
    """
    B, D = x0.shape
    Nsteps = Z.shape[1]
    mu_list: list[torch.Tensor] = []
    sig_list: list[torch.Tensor] = []
    Ys = [x0]
    Y_j = x0
    for j in range(Nsteps):
        mu_j = mu_net(t[j], Y_j)
        sig_j = sig_net(t[j], Y_j) * Z[:, j, :]
        mu_list.append(mu_j)
        sig_list.append(sig_j)
        mu_stack = torch.stack(mu_list, dim=1)    # (B, j+1, D)
        sig_stack = torch.stack(sig_list, dim=1)  # (B, j+1, D)
        w_mu = W_mu[: j + 1].flip(dims=[0]).view(1, -1, 1)
        w_sig = W_sig[: j + 1].flip(dims=[0]).view(1, -1, 1)
        drift_sum = (w_mu * mu_stack).sum(dim=1)
        diffusion_sum = (w_sig * sig_stack).sum(dim=1)
        Y_j = x0 + drift_sum + diffusion_sum
        Ys.append(Y_j)
    return torch.stack(Ys, dim=1)  # (B, Nsteps+1, D)


def train_sve_window(
    slice_path: Path,
    origin: int,
    seed: int,
    out_dir: Path | None = None,
    hidden_dim: int = 64,
    kernel_hidden: int = 32,
    epochs: int = 400,
    B_paths: int = 32,
    B_eval: int = 128,
    lr_net: float = 1e-3,
    lr_kernel: float = 1e-3,
    lr_ic: float = 5e-2,
    grad_clip: float = 1.0,
    weight_decay: float = 1e-3,
    freeze_sigma_steps: int = 200,
    log_every: int = 100,
):
    N = WINDOW_DAYS
    torch.set_num_threads(N_THREADS)
    torch.manual_seed(seed); np.random.seed(seed)

    slc = load_slice(Path(slice_path))
    window_start, sim_end_idx = window_bounds(slc, origin, N)
    sim_len = sim_end_idx - window_start

    print(f"[sve] {slc['country']}/{slc['tag']} origin={origin} "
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
    g_mu = KernelNet(hid=kernel_hidden).to(DEVICE)
    g_sig = KernelNet(hid=kernel_hidden).to(DEVICE)

    # Drift part = μ_θ + drift kernel; diffusion part = σ_φ + diffusion kernel
    # (both frozen during the first freeze_sigma_steps steps).
    drift_params = list(mu_net.parameters()) + list(g_mu.parameters())
    sigma_params = list(sig_net.parameters()) + list(g_sig.parameters())
    pg = [
        {"params": list(mu_net.parameters()), "lr": lr_net,
         "weight_decay": weight_decay},
        {"params": list(g_mu.parameters()), "lr": lr_kernel,
         "weight_decay": weight_decay},
        {"params": list(sig_net.parameters()), "lr": lr_net,
         "weight_decay": weight_decay},
        {"params": list(g_sig.parameters()), "lr": lr_kernel,
         "weight_decay": weight_decay},
        {"params": [log_x0_hidden], "lr": lr_ic},
    ]
    optim = torch.optim.Adam(pg)
    SIG_NET_PG, G_SIG_PG = 2, 3  # parameter groups frozen at the start
    all_params = drift_params + sigma_params + [log_x0_hidden]

    Nsteps = sim_len - 1
    t_grid = torch.linspace(0, float(Nsteps), sim_len, device=DEVICE)
    h_step = 1.0

    best_val = float("inf"); best_state = None

    sigma_frozen = freeze_sigma_steps > 0
    if sigma_frozen:
        optim.param_groups[SIG_NET_PG]["lr"] = 0.0
        optim.param_groups[G_SIG_PG]["lr"] = 0.0

    t0 = time.time()
    for step in range(epochs):
        if sigma_frozen and step >= freeze_sigma_steps:
            optim.param_groups[SIG_NET_PG]["lr"] = lr_net
            optim.param_groups[G_SIG_PG]["lr"] = lr_kernel
            sigma_frozen = False

        x0_full = torch.cat([log_x0_anchor, log_x0_hidden])
        x0 = x0_full.unsqueeze(0).expand(B_paths, LATENT_DIM).contiguous()

        Z = torch.randn(B_paths, Nsteps, LATENT_DIM, device=DEVICE)
        W_mu, W_sig, _ = kernel_weights(g_mu, g_sig, Nsteps, h_step, DEVICE)
        Y = sve_solve(mu_net, sig_net, W_mu, W_sig, t_grid, x0, Z)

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
                "g_mu_state": {k: v.detach().clone()
                               for k, v in g_mu.state_dict().items()},
                "g_sig_state": {k: v.detach().clone()
                                for k, v in g_sig.state_dict().items()},
                "log_x0_hidden": log_x0_hidden.detach().clone(),
            }

        optim.zero_grad(); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in all_params):
            optim.zero_grad()
            continue
        if grad_clip > 0:
            params_to_clip = (list(drift_params)
                              + ([] if sigma_frozen else list(sigma_params))
                              + [log_x0_hidden])
            torch.nn.utils.clip_grad_norm_(params_to_clip, grad_clip)
        optim.step()

        if (step + 1) % log_every == 0:
            print(f"    step {step+1:4d} | loss={loss.item():.4f} | "
                  f"val_mse={val_mse:.4f} | {time.time()-t0:.1f}s", flush=True)

    if best_state is not None:
        mu_net.load_state_dict(best_state["mu_state"])
        sig_net.load_state_dict(best_state["sig_state"])
        g_mu.load_state_dict(best_state["g_mu_state"])
        g_sig.load_state_dict(best_state["g_sig_state"])
        log_x0_hidden_eval = best_state["log_x0_hidden"]
    else:
        log_x0_hidden_eval = log_x0_hidden.detach()

    with torch.no_grad():
        x0_full_eval = torch.cat([log_x0_anchor, log_x0_hidden_eval])
        x0_eval = x0_full_eval.unsqueeze(0).expand(B_eval, LATENT_DIM).contiguous()
        Z_eval = torch.randn(B_eval, Nsteps, LATENT_DIM, device=DEVICE)
        W_mu_e, W_sig_e, k_mu_e = kernel_weights(g_mu, g_sig, Nsteps, h_step,
                                                 DEVICE)
        Y_eval = sve_solve(mu_net, sig_net, W_mu_e, W_sig_e, t_grid, x0_eval,
                           Z_eval)
        # Paths that diverge to a non-finite value are left out of the mean
        # while at least 8 finite paths remain.
        finite_paths = torch.isfinite(Y_eval).all(dim=(1, 2))
        if finite_paths.sum().item() >= 8:
            Y_eval = Y_eval[finite_paths]
        c_pred_full = torch.exp(Y_eval[..., 0]).mean(0).cpu().numpy()
        d_pred_full = torch.exp(Y_eval[..., 1]).mean(0).cpu().numpy()
        k_mu_np = k_mu_e.cpu().numpy()

    forecast_metrics = persistence_anchored_forecast_metrics(
        cases_window.cpu().numpy(), deaths_window.cpu().numpy(),
        c_pred_full, d_pred_full, N,
    )

    metrics = {
        "config": "sve",
        "country": slc["country"], "tag": slc["tag"],
        "origin": int(origin), "seed": int(seed),
        "N": int(N), "window_start": int(window_start),
        "forecast_h": list(FORECAST_H),
        **forecast_metrics,
        # g_μ at lag 0 and at the longest lag Nsteps-1 (72 days), and whether
        # g_μ is non-increasing over all lags.
        "sve_kernel_summary": {
            "drift_kernel_at_lag": {"0": float(k_mu_np[0]),
                                    str(Nsteps - 1): float(k_mu_np[-1])},
            "drift_kernel_monotone_decreasing": bool(
                np.all(np.diff(k_mu_np) <= 1e-6)),
        },
    }

    if out_dir is not None:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"  saved {out_dir}/", flush=True)

    return metrics


def caputo_weights(alpha: torch.Tensor, N: int, h: float):
    """Caputo drift and diffusion weights of nfsde.FSDEAdjoint for N steps."""
    ga = torch.lgamma(alpha).exp()
    ga1 = torch.lgamma(alpha + 1).exp()
    i = torch.arange(N, dtype=torch.float32)
    w_drift = (h ** alpha) * ((i + 1) ** alpha - i ** alpha) / ga1
    w_diff = (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / ga
    return w_drift, w_diff


def check_containment() -> float:
    """The Caputo Neural FSDE is an SVE with power-law kernels.

    Feeds ``sve_solve`` the Caputo weight sequences (χ = 0.7) and compares its
    trajectory with the Caputo solver ``nfsde.FSDEAdjoint`` for the same
    networks, x0 and noise on the 73-step grid of the rolling-origin study,
    with the zero-initialised final layer of the diffusion re-randomised so
    that both terms are exercised. Returns max |Y_sve - Y_caputo|.
    """
    torch.set_num_threads(N_THREADS)
    torch.manual_seed(0)
    D, B, Nsteps, h = LATENT_DIM, 16, WINDOW_DAYS + max(FORECAST_H) - 1, 1.0
    u_alpha = torch.tensor(alpha_to_u(0.7))
    alpha = u_to_alpha(u_alpha)

    mu_net = FreeFormDrift(D, hid=64).to(DEVICE)
    sig_net = FreeFormDiffusion(D, hid=64).to(DEVICE)
    with torch.no_grad():
        sig_net.net.net[-1].weight.normal_(0, 0.3)
        sig_net.net.net[-1].bias.normal_(0, 0.3)

    t_grid = torch.linspace(0, float(Nsteps), Nsteps + 1, device=DEVICE)
    x0 = torch.randn(B, D, device=DEVICE) * 0.5
    Z = torch.randn(B, Nsteps, D, device=DEVICE)
    Y_caputo = adjoint_solve(mu_net, sig_net, t_grid, torch.tensor(h),
                             x0, Z, u_alpha)
    w_drift, w_diff = caputo_weights(alpha, Nsteps, h)
    Y_sve = sve_solve(mu_net, sig_net, w_drift, w_diff, t_grid, x0, Z)
    max_abs = (Y_sve - Y_caputo).abs().max().item()
    print(f"containment check: Y shape {tuple(Y_caputo.shape)}, "
          f"max|Y_sve - Y_caputo| = {max_abs:.3e}", flush=True)
    return max_abs


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Neural SVE baseline (Appendix C.1); run_baselines.py runs "
                    "the rolling-origin sweep.")
    p.add_argument("--check", action="store_true",
                   help="check that the SVE recurrence with Caputo weights "
                        "reproduces the Caputo solver, then exit")
    args = p.parse_args()
    if not args.check:
        p.error("nothing to do: use --check")
    raise SystemExit(0 if check_containment() < 1e-4 else 1)
