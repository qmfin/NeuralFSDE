"""
Fit one model configuration to paths simulated from Bonyah's model (synthetic
χ-recovery study, Appendix C.3; settings of Appendix C.4).

Truth: Bonyah's stochastic fractional model (their Eqs. 7 and 9) with the rate
scalars of their Table 2, all ten noise intensities Λ equal to 0.015,
fractional order χ*, the initial state (10, 1, 1, 2, 1), 40 days on a grid of
400 steps, B_truth = 128 paths.

Configurations (``bonyah_configs.CONFIGS``):
    parametric_fsde : Bonyah drift + structured Λ diffusion + learnable χ
    hybrid          : Bonyah drift + neural σ_φ + learnable χ
    full_neural     : neural μ_θ + neural σ_φ + learnable χ
    neural_sde      : neural μ_θ + neural σ_φ, χ = 1

The rate scalars of the Bonyah drift start from the Table 2 values multiplied
by exp(0.05·z), z standard normal; the Λ of the structured diffusion start at
0.015; χ starts at 0.6.

Loss (sliced 1-Wasserstein): each compartment is divided by the standard
deviation of its truth paths; at every time step and for every compartment
the B_train = 64 model paths and 64 truth paths drawn from the truth set are
sorted, and the loss is the mean absolute difference of the sorted samples,
averaged over time steps and compartments.

Optimisation: 800 Adam steps, learning rate 1e-3 for the drift and diffusion
parameters and 1e-2 for u_χ, gradient-norm clip 0.5. The parameters with the
lowest loss so far are kept; a step whose loss is not finite restores them,
and a step with non-finite gradients is skipped.

Outputs in ``out_dir``:
    metrics.json : alpha_final (χ after the last step), alpha_err
                   (|alpha_final - χ*|), eval_loss (the loss of 128 fresh
                   model paths against the 128 truth paths at the kept
                   parameters) and, for the Bonyah drift, params_recovered
                   and params_truth;
    history.npz  : per-step loss and χ (Figure 9), the time grid, the truth
                   paths and the 128 model paths (Figure 10).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from nfsde import adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402

from model import CovidParams, ParametricDrift, K_NOISE, PARAM_NAMES  # noqa: E402
from bonyah_configs import make_model, ALPHA_ONE_U, CONFIGS  # noqa: E402
from simulate import simulate, default_x0  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(
    config: str,
    alpha_true: float,
    out_dir: Path,
    alpha_init: float = 0.6,
    Lambda_scalar: float = 0.015,
    T: float = 40.0,
    N: int = 400,
    B_truth: int = 128,
    B_train: int = 64,
    epochs: int = 800,
    lr_net: float = 1e-3,
    lr_alpha: float = 1e-2,
    perturb: float = 0.05,
    grad_clip: float = 0.5,
    seed: int = 0,
    log_every: int = 300,
):
    assert config in CONFIGS, f"unknown config {config}; pick one of {CONFIGS}"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed); np.random.seed(seed)
    print(f"config {config}, χ* = {alpha_true}", flush=True)

    # ------------------------------------------------------------------ truth
    truth = simulate(
        params=CovidParams.bonyah_table2(),
        alpha=alpha_true, Lambda_scalar=Lambda_scalar,
        T=T, N=N, B=B_truth, seed=seed, device=DEVICE,
    )
    Y_truth = truth["Y"]                       # (B_truth, N+1, 5)
    t_grid = truth["t"]                        # (N+1,)
    h = torch.tensor(T / N, device=DEVICE)

    scale = Y_truth.std(dim=(0, 1)) + 1e-2     # (5,)

    # ------------------------------------------------------------------ model
    init_params = CovidParams.bonyah_table2()
    mu_net, sig_net, alpha_learnable = make_model(
        config, scale, init_params=init_params, perturb=perturb, seed=seed,
        Lambda_init=Lambda_scalar,
    )
    mu_net = mu_net.to(DEVICE); sig_net = sig_net.to(DEVICE)

    if alpha_learnable:
        u_alpha = torch.tensor(alpha_to_u(alpha_init), device=DEVICE,
                               requires_grad=True)
    else:
        u_alpha = torch.tensor(ALPHA_ONE_U, device=DEVICE)

    mu_params = list(mu_net.parameters())
    sig_params = list(sig_net.parameters())
    pg = [
        {"params": mu_params, "lr": lr_net},
        {"params": sig_params, "lr": lr_net},
    ]
    if alpha_learnable:
        pg.append({"params": [u_alpha], "lr": lr_alpha})
    optim = torch.optim.Adam(pg)
    trainable = mu_params + sig_params + ([u_alpha] if alpha_learnable else [])

    x0 = default_x0(B_train, device=DEVICE)

    # ----------------------------------------------------------------- training
    losses, alphas = [], []
    best_state = None
    best_loss = float("inf")
    for step in range(epochs):
        idx = torch.randperm(B_truth, device=DEVICE)[:B_train]
        Yt_sorted_step, _ = (Y_truth[idx] / scale).sort(dim=0)

        Z = torch.randn(B_train, N, K_NOISE, device=DEVICE)
        Y_pred = adjoint_solve(mu_net, sig_net, t_grid, h, x0, Z, u_alpha)

        Yp_sorted, _ = (Y_pred / scale).sort(dim=0)
        loss = (Yp_sorted - Yt_sorted_step).abs().mean()

        if not torch.isfinite(loss):
            if best_state is not None:
                mu_net.load_state_dict(best_state["mu"])
                sig_net.load_state_dict(best_state["sig"])
                if alpha_learnable:
                    u_alpha.data.copy_(best_state["u_alpha"])
            losses.append(best_loss)
            alphas.append(u_to_alpha(u_alpha).item())
            continue

        # Keep the parameters that produced the lowest loss so far.
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {
                "mu": {k: v.detach().clone() for k, v in mu_net.state_dict().items()},
                "sig": {k: v.detach().clone() for k, v in sig_net.state_dict().items()},
                "u_alpha": u_alpha.detach().clone(),
            }

        optim.zero_grad(); loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all()
               for p in trainable):
            optim.zero_grad()
            losses.append(loss.item())
            alphas.append(u_to_alpha(u_alpha).item())
            continue
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=grad_clip)
        optim.step()

        losses.append(loss.item())
        alphas.append(u_to_alpha(u_alpha).item())

        if (step + 1) % log_every == 0:
            print(f"  step {step+1:4d} | loss={loss.item():.4f} | "
                  f"χ={alphas[-1]:.4f}", flush=True)

    if best_state is not None:
        mu_net.load_state_dict(best_state["mu"])
        sig_net.load_state_dict(best_state["sig"])
        if alpha_learnable:
            u_alpha.data.copy_(best_state["u_alpha"])

    # ------------------------------------------------------------- final eval
    with torch.no_grad():
        Z_eval = torch.randn(B_truth, N, K_NOISE, device=DEVICE)
        x0_eval = default_x0(B_truth, device=DEVICE)
        Y_pred_full = adjoint_solve(
            mu_net, sig_net, t_grid, h, x0_eval, Z_eval, u_alpha.detach()
        )
        Yp_full_sorted, _ = (Y_pred_full / scale).sort(dim=0)
        Yt_full_sorted, _ = (Y_truth / scale).sort(dim=0)
        eval_loss = (Yp_full_sorted - Yt_full_sorted).abs().mean().item()

    print(f"χ after the last step = {alphas[-1]:.4f} (χ* = {alpha_true}); "
          f"loss at the kept parameters = {eval_loss:.4f}", flush=True)

    # ----------------------------------------------------------- save outputs
    np.savez(
        out_dir / "history.npz",
        losses=np.asarray(losses),
        alphas=np.asarray(alphas),
        t=t_grid.cpu().numpy(),
        Y_truth=Y_truth.cpu().numpy(),
        Y_pred=Y_pred_full.cpu().numpy(),
    )
    metrics = {
        "config": config,
        "alpha_true": alpha_true,
        "alpha_final": float(alphas[-1]),
        "alpha_err": float(abs(alphas[-1] - alpha_true)),
        "eval_loss": float(eval_loss),
    }
    if isinstance(mu_net, ParametricDrift):
        metrics["params_truth"] = {n: getattr(init_params, n) for n in PARAM_NAMES}
        metrics["params_recovered"] = mu_net.named_param_dict()
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics
