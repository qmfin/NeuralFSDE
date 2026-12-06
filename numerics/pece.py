"""
Predictor-corrector (PECE) forward for the Caputo FSDE, and the
discretisation-sensitivity study of Appendix B.3 "Predictor-Corrector Forward".

Scheme
------
Forward model (Caputo FSDE, alpha in (1/2, 1]):

    X(t_{n+1}) = x0 + (1/Gamma(a)) int_0^{t_{n+1}} (t_{n+1}-s)^{a-1} mu(X_s) ds
                    + (1/Gamma(a)) int_0^{t_{n+1}} (t_{n+1}-s)^{a-1} sigma(X_s) dW_s

* EM (the paper's solver, = fractional Adams-Bashforth / product-rectangle):
    drift weight      w_i = (dt^a / Gamma(a+1)) ((i+1)^a - i^a)
    diffusion weight  v_i = (dt^(a-1/2) / Gamma(a)) (i+1)^(a-1)   (left-point rule)
  where i = n - k counts steps into the past and the diffusion weight
  multiplies the standard-normal increment Z_k (dW_k = sqrt(dt) Z_k).

* PECE (Diethelm-Ford-Freed predictor-corrector), DRIFT ONLY:
    predictor  = the EM step above;
    corrector  = product-trapezoidal (Adams-Moulton) weights on the drift
                 history with the drift evaluated once at the predicted point:
      X_{n+1} = x0 + (dt^a/Gamma(a+2)) [ mu(t_{n+1}, X^P_{n+1})
                                          + a0(n) mu_0
                                          + sum_{k=1}^{n} c_{n-k} mu_k ]
                   + (left-point diffusion sum, unchanged)
      c_i   = (i+2)^{a+1} + i^{a+1} - 2 (i+1)^{a+1}
      a0(n) = n^{a+1} - (n - a)(n+1)^a
  The DIFFUSION term keeps the left-point rule in both predictor and
  corrector (standard scoping for fractional SDEs: the stochastic integrand
  is not differentiable in time, so a trapezoidal rule on it has no order
  advantage; PECE targets the drift-quadrature error).

Toy dynamics (as in toy_sanity.py): D^alpha X = cos(X) + sin(X) dW/dt, X(0) = 0.

Sub-commands (the three checks of Appendix B.3)
------------
  agree  : (i) terminal W1 distance between EM and PECE on a shared fine noise
           path (N=4096, B=4096), and the Monte Carlo floor (PECE against PECE
           with independent noise), for alpha in {0.6, 0.75, 0.9};
           (ii) at N=100, the time-averaged W1 distance of each scheme to the
           fine PECE reference.
  train  : (iii) toy alpha-recovery with autograd through the PECE forward.

Output: _outputs/pece/agree_results.json (fine_grid[alpha]:
terminal_W1_EM_vs_PECE_sameZ, terminal_W1_noise_floor_PECE_Z1_vs_Z2;
error_vs_N[alpha]["100"]: avgW1_EM, avgW1_PECE) and
_outputs/pece/train_pece_results.json (final_alpha).

Usage:
    uv run python numerics/pece.py agree
    uv run python numerics/pece.py train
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

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from nfsde import TimeInvNet, alpha_to_u, u_to_alpha  # noqa: E402

OUT_DIR = CODE_DIR / "_outputs" / "pece"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------------------------------------------------------
# Ground-truth dynamics (same toy as toy_sanity.py).
# -----------------------------------------------------------------------------
class CosDrift(nn.Module):
    def forward(self, t, x):
        return torch.cos(x)


class SinDiffusion(nn.Module):
    def forward(self, t, x):
        return torch.sin(x)


class ZeroDiffusion(nn.Module):
    """Zero diffusion, for the drift-only check of numerics/convergence.py."""
    def forward(self, t, x):
        return torch.zeros_like(x)


# -----------------------------------------------------------------------------
# Weight construction (float64 internally, cast to working dtype).
# -----------------------------------------------------------------------------
def _weights(N: int, dt: float, a: float, device, dtype):
    i = torch.arange(N, dtype=torch.float64, device=device)
    ga = math.gamma(a)
    ga1 = math.gamma(a + 1.0)
    ga2 = math.gamma(a + 2.0)
    w_dr = (dt ** a) * ((i + 1) ** a - i ** a) / ga1              # rectangle
    w_df = (dt ** (a - 0.5)) * ((i + 1) ** (a - 1.0)) / ga        # left point
    c = (i + 2) ** (a + 1) + i ** (a + 1) - 2 * (i + 1) ** (a + 1)  # trapezoid interior
    a0 = i ** (a + 1) - (i - a) * (i + 1) ** a                     # trapezoid k=0 boundary
    pref = (dt ** a) / ga2
    to = lambda x: x.to(dtype)
    return to(w_dr), to(w_df), to(c), to(a0), pref


# -----------------------------------------------------------------------------
# Fast (no-grad) solvers, generic dtype/device. Match FSDEAdjoint.forward.
# -----------------------------------------------------------------------------
@torch.no_grad()
def em_solve(mu_net, sigma_net, t, dt, x0, Z, a: float):
    B, D = x0.shape
    N = Z.shape[1]
    dev, dtp = x0.device, x0.dtype
    w_dr, w_df, _, _, _ = _weights(N, dt, a, dev, dtp)
    wr_dr = w_dr.flip(0)   # wr_dr[N-1-j : N] aligns with cache[:, :j+1]
    wr_df = w_df.flip(0)

    Y = torch.empty(B, N + 1, D, device=dev, dtype=dtp)
    Y[:, 0] = x0
    mu_c = torch.empty(B, N, D, device=dev, dtype=dtp)
    sg_c = torch.empty(B, N, D, device=dev, dtype=dtp)
    for j in range(N):
        mu_c[:, j] = mu_net(t[j], Y[:, j])
        sg_c[:, j] = sigma_net(t[j], Y[:, j]) * Z[:, j]
        dr = torch.sum(wr_dr[N - 1 - j:].view(1, -1, 1) * mu_c[:, :j + 1], dim=1)
        df = torch.sum(wr_df[N - 1 - j:].view(1, -1, 1) * sg_c[:, :j + 1], dim=1)
        Y[:, j + 1] = x0 + dr + df
    return Y


@torch.no_grad()
def pece_solve(mu_net, sigma_net, t, dt, x0, Z, a: float):
    B, D = x0.shape
    N = Z.shape[1]
    dev, dtp = x0.device, x0.dtype
    w_dr, w_df, c, a0, pref = _weights(N, dt, a, dev, dtp)
    wr_dr = w_dr.flip(0)
    wr_df = w_df.flip(0)
    cr = c.flip(0)         # cr[N-j : N] aligns with cache[:, 1:j+1]

    Y = torch.empty(B, N + 1, D, device=dev, dtype=dtp)
    Y[:, 0] = x0
    mu_c = torch.empty(B, N, D, device=dev, dtype=dtp)
    sg_c = torch.empty(B, N, D, device=dev, dtype=dtp)
    for j in range(N):
        mu_c[:, j] = mu_net(t[j], Y[:, j])
        sg_c[:, j] = sigma_net(t[j], Y[:, j]) * Z[:, j]
        df = torch.sum(wr_df[N - 1 - j:].view(1, -1, 1) * sg_c[:, :j + 1], dim=1)
        # predictor: fractional Euler (rectangle) step
        dr_p = torch.sum(wr_dr[N - 1 - j:].view(1, -1, 1) * mu_c[:, :j + 1], dim=1)
        Y_p = x0 + dr_p + df
        # corrector: product trapezoid on the drift, left-point diffusion kept
        hist = a0[j] * mu_c[:, 0]
        if j >= 1:
            hist = hist + torch.sum(cr[N - j:].view(1, -1, 1) * mu_c[:, 1:j + 1], dim=1)
        Y[:, j + 1] = x0 + pref * (mu_net(t[j + 1], Y_p) + hist) + df
    return Y


# -----------------------------------------------------------------------------
# Differentiable PECE forward (autograd through everything incl. u_alpha).
# -----------------------------------------------------------------------------
def pece_solve_autograd(mu_net, sigma_net, t, h, x0, Z, u_alpha):
    """h: 0-dim tensor step size; u_alpha: 0-dim tensor (requires_grad ok)."""
    B, D = x0.shape
    N = Z.shape[1]
    dev, dtp = x0.device, x0.dtype
    alpha = 0.5 + 0.5 * torch.sigmoid(u_alpha)

    i = torch.arange(N, dtype=dtp, device=dev)
    ip1 = i + 1.0
    i_safe = torch.clamp(i, min=1.0)
    zeros = torch.zeros((), dtype=dtp, device=dev)
    # 0**alpha and 0**(alpha+1): guard the autograd 0*log(0) NaN.
    pow_i_a = torch.where(i > 0, i_safe ** alpha, zeros)
    pow_i_a1 = torch.where(i > 0, i_safe ** (alpha + 1.0), zeros)
    g_a = torch.exp(torch.lgamma(alpha))
    g_a1 = torch.exp(torch.lgamma(alpha + 1.0))
    g_a2 = torch.exp(torch.lgamma(alpha + 2.0))

    w_dr = (h ** alpha) * (ip1 ** alpha - pow_i_a) / g_a1
    w_df = (h ** (alpha - 0.5)) * (ip1 ** (alpha - 1.0)) / g_a
    cvec = (i + 2.0) ** (alpha + 1.0) + pow_i_a1 - 2.0 * ip1 ** (alpha + 1.0)
    a0 = pow_i_a1 - (i - alpha) * ip1 ** alpha
    pref = (h ** alpha) / g_a2

    wr_dr = w_dr.flip(0)
    wr_df = w_df.flip(0)
    cr = cvec.flip(0)

    Y_list = [x0]
    mu_h = None    # (B, j+1, D) drift history
    sg_h = None    # (B, j+1, D) sigma*Z history
    for j in range(N):
        y = Y_list[j]
        mu_j = mu_net(t[j], y).unsqueeze(1)
        sg_j = (sigma_net(t[j], y) * Z[:, j]).unsqueeze(1)
        mu_h = mu_j if mu_h is None else torch.cat([mu_h, mu_j], dim=1)
        sg_h = sg_j if sg_h is None else torch.cat([sg_h, sg_j], dim=1)

        df = torch.sum(wr_df[N - 1 - j:].view(1, -1, 1) * sg_h, dim=1)
        dr_p = torch.sum(wr_dr[N - 1 - j:].view(1, -1, 1) * mu_h, dim=1)
        Y_p = x0 + dr_p + df

        hist = a0[j] * mu_h[:, 0]
        if j >= 1:
            hist = hist + torch.sum(cr[N - j:].view(1, -1, 1) * mu_h[:, 1:], dim=1)
        Y_list.append(x0 + pref * (mu_net(t[j + 1], Y_p) + hist) + df)
    return torch.stack(Y_list, dim=1)


# -----------------------------------------------------------------------------
# 1-D empirical Wasserstein-1 between equal-size samples.
# -----------------------------------------------------------------------------
def w1(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.flatten().sort().values - b.flatten().sort().values).abs().mean().item()


# =============================================================================
# agree : fine-grid scheme agreement + error vs N
# =============================================================================
def cmd_agree():
    T, B, N_ref = 1.0, 4096, 4096
    alphas = [0.6, 0.75, 0.9]
    Ns = [100]                     # each N draws its own noise (seed below)
    mu, sg = CosDrift(), SinDiffusion()
    x0 = torch.zeros(B, 1, device=DEVICE)
    results = {"config": {"T": T, "B": B, "N_ref": N_ref, "alphas": alphas, "Ns": Ns,
                          "device": str(DEVICE), "dtype": "float32",
                          "note": ("fine_grid: EM-vs-PECE uses the SAME fine noise Z1 (pure "
                                   "scheme difference); floor = PECE(Z1) vs PECE(Z2) with "
                                   "independent Z2. error_vs_N: coarse runs use independent "
                                   "noise per N (shared between EM and PECE at that N); "
                                   "reference times matched by nearest fine index.")},
               "fine_grid": {}, "error_vs_N": {}}

    for a in alphas:
        torch.manual_seed(1000 + int(a * 100))
        t_ref = torch.linspace(0, T, N_ref + 1, device=DEVICE)
        Z1 = torch.randn(B, N_ref, 1, device=DEVICE)
        Z2 = torch.randn(B, N_ref, 1, device=DEVICE)

        tic = time.time()
        Y_em = em_solve(mu, sg, t_ref, T / N_ref, x0, Z1, a)
        t_em = time.time() - tic
        tic = time.time()
        Y_pc = pece_solve(mu, sg, t_ref, T / N_ref, x0, Z1, a)
        t_pc = time.time() - tic
        Y_pc2 = pece_solve(mu, sg, t_ref, T / N_ref, x0, Z2, a)

        fine = {
            "terminal_W1_EM_vs_PECE_sameZ": w1(Y_em[:, -1], Y_pc[:, -1]),
            "terminal_W1_noise_floor_PECE_Z1_vs_Z2": w1(Y_pc[:, -1], Y_pc2[:, -1]),
        }
        results["fine_grid"][str(a)] = fine
        print(f"[fine grid] alpha={a}: W1(EM,PECE|sameZ)={fine['terminal_W1_EM_vs_PECE_sameZ']:.3e}  "
              f"floor={fine['terminal_W1_noise_floor_PECE_Z1_vs_Z2']:.3e}  "
              f"(em {t_em:.1f}s, pece {t_pc:.1f}s)", flush=True)

        # ---- error vs resolution, reference = PECE fine grid (Z1) ----
        results["error_vs_N"][str(a)] = {}
        for N in Ns:
            torch.manual_seed(2000 + int(a * 100) * 10 + N)
            t_c = torch.linspace(0, T, N + 1, device=DEVICE)
            Zc = torch.randn(B, N, 1, device=DEVICE)
            Yc_em = em_solve(mu, sg, t_c, T / N, x0, Zc, a)
            Yc_pc = pece_solve(mu, sg, t_c, T / N, x0, Zc, a)
            ridx = [int(round(j * N_ref / N)) for j in range(1, N + 1)]
            em_w, pc_w = [], []
            for j, r in enumerate(ridx, start=1):
                em_w.append(w1(Yc_em[:, j], Y_pc[:, r]))
                pc_w.append(w1(Yc_pc[:, j], Y_pc[:, r]))
            row = {
                "avgW1_EM": float(np.mean(em_w)),
                "avgW1_PECE": float(np.mean(pc_w)),
            }
            results["error_vs_N"][str(a)][str(N)] = row
            print(f"[error vs N] alpha={a} N={N:4d}: avgW1 EM={row['avgW1_EM']:.4e}  "
                  f"PECE={row['avgW1_PECE']:.4e}", flush=True)
        del Y_em, Y_pc, Y_pc2
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "agree_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'agree_results.json'}")
    return 0


# =============================================================================
# train : alpha recovery through the PECE forward
# =============================================================================
def cmd_train(T=1.0, N=100, B=1024, true_alpha=0.75, init_alpha=0.55,
              lr_net=5e-3, lr_alpha=2e-2, epochs=2000, seed=0):
    torch.manual_seed(seed)
    print(f"Device {DEVICE}; PECE alpha-recovery: N={N} B={B} epochs={epochs}", flush=True)

    h = torch.tensor(T / N, device=DEVICE)
    t = torch.linspace(0, T, N + 1, device=DEVICE)
    x0 = torch.zeros(B, 1, device=DEVICE)

    # truth: PECE at the same grid (mirrors toy_sanity, which uses EM for both)
    mu_true, sig_true = CosDrift(), SinDiffusion()
    Z_truth = torch.randn(B, N, 1, device=DEVICE)
    Y_truth = pece_solve(mu_true, sig_true, t, T / N, x0, Z_truth, true_alpha)
    Yt_sorted, _ = Y_truth.sort(dim=0)
    print(f"truth: mean={Y_truth.mean():.3f} std={Y_truth.std():.3f}", flush=True)

    mu_net = TimeInvNet(1, 64, 1).to(DEVICE)
    sig_net = TimeInvNet(1, 64, 1).to(DEVICE)
    u_alpha = torch.tensor(alpha_to_u(init_alpha), device=DEVICE, requires_grad=True)
    optim = torch.optim.Adam([
        {"params": list(mu_net.parameters()) + list(sig_net.parameters()), "lr": lr_net},
        {"params": [u_alpha], "lr": lr_alpha},
    ])

    losses, alphas = [], []
    t0 = time.time()
    for step in range(epochs):
        Z = torch.randn(B, N, 1, device=DEVICE)
        Y = pece_solve_autograd(mu_net, sig_net, t, h, x0, Z, u_alpha)
        Yp_sorted, _ = Y.sort(dim=0)
        loss = (Yp_sorted - Yt_sorted).abs().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())
        alphas.append(u_to_alpha(u_alpha).item())
        if (step + 1) % 100 == 0:
            print(f"  step {step+1:4d} | loss={loss.item():.4f} | "
                  f"alpha={alphas[-1]:.4f} | {time.time()-t0:.1f}s", flush=True)

    final_alpha = alphas[-1]
    print(f"Training done in {time.time()-t0:.1f}s")
    print(f"final alpha = {final_alpha:.4f} (truth {true_alpha})", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = {"config": {"T": T, "N": N, "B": B, "true_alpha": true_alpha,
                      "init_alpha": init_alpha, "lr_net": lr_net, "lr_alpha": lr_alpha,
                      "epochs": epochs, "seed": seed, "device": str(DEVICE),
                      "truth_solver": "pece", "model_solver": "pece_autograd"},
           "final_alpha": final_alpha,
           "alphas": alphas, "losses": losses,
           "train_seconds": time.time() - t0}
    with open(OUT_DIR / "train_pece_results.json", "w") as f:
        json.dump(out, f)
    print(f"Saved {OUT_DIR / 'train_pece_results.json'}")
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["agree", "train"])
    args = p.parse_args()
    sys.exit({"agree": cmd_agree, "train": cmd_train}[args.cmd]())
