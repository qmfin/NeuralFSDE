"""
Toy α-recovery (Section 4.1, Figure 1): train a Neural FSDE to recover a known
FSDE from sample paths.

Ground truth:
    {}_0^C D_t^α X(t) = cos(X(t)) + sin(X(t)) · dW(t)/dt,    α = 0.75, X(0) = 0.

Model:
    Neural FSDE with MLP drift μ_θ and diffusion σ_φ, learnable α (init 0.55).

Setting (Section 4.1): N = 100 steps on [0, 1], B = 1024 truth paths,
time-invariant 3-layer MLP heads (hidden 64, tanh), 2000 Adam steps with
learning rates 5e-3 (networks) and 2e-2 (u_α).

Loss:
    1-Wasserstein distance between generated and truth samples at each time
    step, averaged over steps: the mean absolute difference between sorted
    samples (closed form for 1-D distributions).

Outputs (in _outputs/):
    toy_alpha_recovery.json   final α̂ (the last training step; 0.7516 in the
                              paper), the α and loss trajectories, and the path
                              mean and standard deviation of truth and model.
    fsde_learned_dynamics.pdf the three panels of Figure 1: path mean ± 1 s.d.,
                              marginal densities at t ∈ {0.10, 0.25, 0.50, 0.99},
                              and α over training. If alpha_init_sensitivity.py
                              has been run, its 15 trajectories (Appendix A.1)
                              are drawn in the right panel as in Figure 1.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
OUT_DIR = CODE_DIR / "_outputs"

from nfsde import TimeInvNet, adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# Ground-truth μ and σ wrapped as nn.Modules so they slot into FSDEAdjoint.
# -----------------------------------------------------------------------------
class CosDrift(nn.Module):
    def forward(self, t, x):
        return torch.cos(x)


class SinDiffusion(nn.Module):
    def forward(self, t, x):
        return torch.sin(x)


# -----------------------------------------------------------------------------
# Simple Gaussian KDE (avoids a scipy dependency).
# -----------------------------------------------------------------------------
def kde(samples: np.ndarray, x_grid: np.ndarray, bw: float | None = None) -> np.ndarray:
    n = samples.size
    if bw is None:
        bw = 1.06 * samples.std() * n ** (-0.2)  # Silverman's rule of thumb
    diff = (x_grid[:, None] - samples[None, :]) / bw
    return np.exp(-0.5 * diff ** 2).sum(axis=1) / (n * bw * math.sqrt(2 * math.pi))


# -----------------------------------------------------------------------------
# Main experiment.
# -----------------------------------------------------------------------------
def run(
    T: float = 1.0,
    N: int = 100,
    B: int = 1024,
    true_alpha: float = 0.75,
    init_alpha: float = 0.55,
    lr_net: float = 5e-3,
    lr_alpha: float = 2e-2,
    epochs: int = 2000,
    seed: int = 0,
):
    torch.manual_seed(seed)
    print(f"Using device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    h = torch.tensor(T / N, device=DEVICE)
    t = torch.linspace(0, T, N + 1, device=DEVICE)
    x0 = torch.zeros(B, 1, device=DEVICE)

    # ---------- generate truth ----------
    print(f"Generating B={B} truth paths at α={true_alpha}…")
    mu_true = CosDrift().to(DEVICE)
    sig_true = SinDiffusion().to(DEVICE)
    u_true = torch.tensor(alpha_to_u(true_alpha), device=DEVICE)
    Z_truth = torch.randn(B, N, 1, device=DEVICE)
    with torch.no_grad():
        Y_truth = adjoint_solve(mu_true, sig_true, t, h, x0, Z_truth, u_true)
    print(f"  Y_truth: shape={tuple(Y_truth.shape)}, "
          f"mean={Y_truth.mean():.3f}, std={Y_truth.std():.3f}")

    Yt_sorted, _ = Y_truth.sort(dim=0)

    # ---------- train ----------
    print(f"Training Neural FSDE: α init {init_alpha} → target {true_alpha}, "
          f"lr_net={lr_net}, lr_alpha={lr_alpha}, epochs={epochs}")
    # Time-invariant nets: the truth has no explicit t-dependence, so we forbid
    # it in the model too. Otherwise μ_θ(t,x) and σ_φ(t,x) can absorb the wrong
    # α by reshaping their time profile, leaving α weakly identified.
    mu_net = TimeInvNet(1, 64, 1).to(DEVICE)
    sig_net = TimeInvNet(1, 64, 1).to(DEVICE)
    u_alpha = torch.tensor(alpha_to_u(init_alpha), device=DEVICE,
                           requires_grad=True)

    optim = torch.optim.Adam([
        {"params": list(mu_net.parameters()) + list(sig_net.parameters()),
         "lr": lr_net},
        {"params": [u_alpha], "lr": lr_alpha},
    ])

    losses, alphas = [], []
    t0 = time.time()
    for step in range(epochs):
        Z = torch.randn(B, N, 1, device=DEVICE)
        Y = adjoint_solve(mu_net, sig_net, t, h, x0, Z, u_alpha)

        Yp_sorted, _ = Y.sort(dim=0)
        loss = (Yp_sorted - Yt_sorted).abs().mean()

        optim.zero_grad()
        loss.backward()
        optim.step()

        losses.append(loss.item())
        alphas.append(u_to_alpha(u_alpha).item())

        if (step + 1) % 100 == 0:
            print(f"  step {step+1:4d} | loss={loss.item():.4f} | "
                  f"α={alphas[-1]:.4f} | {time.time()-t0:.1f}s")
    print(f"Training done in {time.time()-t0:.1f}s")
    print(f"Final α = {alphas[-1]:.4f}  (target {true_alpha})")

    # ---------- eval (fresh noise) ----------
    Z_eval = torch.randn(B, N, 1, device=DEVICE)
    with torch.no_grad():
        Y_pred = adjoint_solve(mu_net, sig_net, t, h, x0, Z_eval,
                               u_alpha.detach())

    t_np = t.cpu().numpy()
    Y_true_np = Y_truth.squeeze(-1).cpu().numpy()
    Y_pred_np = Y_pred.squeeze(-1).cpu().numpy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "toy_alpha_recovery.json"
    out_json.write_text(json.dumps({
        "settings": {"T": T, "N": N, "B": B, "true_alpha": true_alpha,
                     "init_alpha": init_alpha, "lr_net": lr_net,
                     "lr_alpha": lr_alpha, "epochs": epochs, "seed": seed},
        "final_alpha": alphas[-1],
        "alpha_traj": alphas,
        "loss_traj": losses,
        "t": t_np.tolist(),
        "path_mean_true": Y_true_np.mean(0).tolist(),
        "path_std_true": Y_true_np.std(0).tolist(),
        "path_mean_generated": Y_pred_np.mean(0).tolist(),
        "path_std_generated": Y_pred_np.std(0).tolist(),
    }, indent=1))
    print(f"Saved {out_json}")

    plot(t_np, Y_true_np, Y_pred_np, alphas, true_alpha)


def plot(t, Y_true, Y_pred, alphas, true_alpha):
    """The three panels of Figure 1."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

    # Left: path mean ± 1 s.d. envelope
    ax = axes[0]
    m_t, s_t = Y_true.mean(0), Y_true.std(0)
    m_p, s_p = Y_pred.mean(0), Y_pred.std(0)
    ax.plot(t, m_t, color="C0", lw=2, label="true mean")
    ax.fill_between(t, m_t - s_t, m_t + s_t, color="C0", alpha=0.2,
                    label=r"true $\pm 1\sigma$")
    ax.plot(t, m_p, "--", color="C3", lw=2, label="generated mean")
    ax.fill_between(t, m_p - s_p, m_p + s_p, color="C3", alpha=0.15,
                    label=r"generated $\pm 1\sigma$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("$X(t)$")
    ax.set_title("Path mean $\\pm 1$ s.d.")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, ls=":", lw=0.5)

    # Middle: marginal densities at four times (Gaussian KDE)
    ax = axes[1]
    times = [0.10, 0.25, 0.50, 0.99]
    cmap = plt.cm.viridis
    all_X = np.concatenate([Y_true.flatten(), Y_pred.flatten()])
    xlo, xhi = np.percentile(all_X, [0.5, 99.5])
    pad = 0.1 * (xhi - xlo)
    x_grid = np.linspace(xlo - pad, xhi + pad, 200)

    for k, tt in enumerate(times):
        idx = int(round(tt * (len(t) - 1)))
        c = cmap(k / max(1, len(times) - 1))
        ax.plot(x_grid, kde(Y_true[:, idx], x_grid), color=c, lw=2)
        ax.plot(x_grid, kde(Y_pred[:, idx], x_grid), color=c, lw=1.5, ls="--")
    handles = [plt.Line2D([], [], color="gray", lw=2, label="true"),
               plt.Line2D([], [], color="gray", lw=1.5, ls="--",
                          label="generated")]
    handles += [plt.Line2D([], [], color=cmap(k / max(1, len(times) - 1)),
                            lw=2, label=f"$t={tt:.2f}$")
                for k, tt in enumerate(times)]
    ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper right")
    ax.set_xlabel("$X(t)$")
    ax.set_ylabel("Density")
    ax.set_title("Marginals at four times")
    ax.set_xlim(x_grid[0], x_grid[-1])

    # Right: α over training. The 15 runs of Appendix A.1, if available, and
    # this run in black (25-step moving average); dashed: the true value.
    ax = axes[2]
    a1 = OUT_DIR / "alpha_init_sensitivity" / "alpha_init.json"
    if a1.exists():
        runs = json.loads(a1.read_text())["trajectories"]
        inits = sorted({r["init_alpha"] for r in runs})
        for r in runs:
            k = inits.index(r["init_alpha"])
            ax.plot(r["alpha_traj"], lw=0.8, alpha=0.6,
                    color=plt.cm.viridis(k / max(1, len(inits) - 1)))
    win = 25
    smooth = np.convolve(alphas, np.ones(win) / win, mode="valid")
    ax.plot(np.arange(win - 1, len(alphas)), smooth, color="black", lw=1.8,
            label="this run")
    ax.axhline(true_alpha, color="gray", ls="--", lw=1.2,
               label=fr"true $\alpha={true_alpha}$")
    ax.set_xlabel("Training step")
    ax.set_ylabel(r"$\alpha$")
    ax.set_title(r"Learned $\alpha$")
    ax.set_ylim(0.50, 1.0)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, ls=":", lw=0.5)

    fig.tight_layout()
    out = OUT_DIR / "fsde_learned_dynamics.pdf"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    run()
