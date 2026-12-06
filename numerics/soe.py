"""
Sum-of-exponentials (SOE) fast kernel for the Caputo Neural FSDE forward pass,
and the accuracy / cost / training study of Appendix B.4 "Sum-of-Exponentials
Kernel".

Kernel facts (matching nfsde.py FSDEAdjoint.forward):
    drift   w_mu[i]  = h^a ((i+1)^a - i^a) / Gamma(a+1)
                     = (1/Gamma(a)) * int_{ih}^{(i+1)h} t^{a-1} dt
    diff    w_sig[i] = h^{a-1/2} (i+1)^{a-1} / Gamma(a)
                     = h^{-1/2} ((i+1)h)^{a-1} / Gamma(a)

SOE representation: the power-law kernel is a Laplace transform,
    t^{a-1} = (1/Gamma(1-a)) int_0^inf lam^{-a} e^{-lam t} dlam,
so on K FIXED log-spaced nodes lam_k (alpha-independent) both weight sequences
become geometric mixtures
    w[i] ~= sum_k d_k(alpha) r_k^i,      r_k = e^{-lam_k h}.
The most recent p = 2 weights are kept EXACT (the kernel is singular there);
the tail i >= p is carried by K running accumulators
    A_k(j) = r_k A_k(j-1) + r_k^p v[j-p],   tail(j) = sum_k d_k A_k(j),
giving O(N K) total cost instead of O(N^2).

The coefficients d_k(alpha) solve a relative-error-weighted linear least-squares
fit of the exact weight sequence. The design matrix depends only on the fixed
nodes and the targets are analytic in alpha, so d_k(alpha) is a differentiable
function of alpha (differentiable QR solve in torch) and alpha stays learnable.
Configuration of the paper: K = 16 nodes on [0.1/T, 5/dt], p = 2.

The SOE forward is differentiated by plain autograd; no SOE adjoint is
implemented.

Stages (--stage; independent of each other):
    weights   relative error of the SOE weights against the exact ones at
              N = 4096 for alpha in {0.55, 0.6, 0.75, 0.9}   -> max_rel_err
    selftest  autograd alpha-gradient through the SOE forward against a central
              finite difference                              -> alpha_grad_rel_diff
    paths     SOE vs exact paths on matched noise at N = 100 (max_abs_dev) and
              the Monte Carlo floor (w1_floor_mean: terminal W1 between two
              exact runs with independent noise)
    timing    single CPU thread, exact O(N^2) vs SOE O(NK) forward for
              N = 128..32768 (exact_s, soe_s; exponents slope_*_tail4 fitted
              over N = 4096..32768)
    train     toy alpha-recovery of Section 4.1 through the SOE forward and
              through the exact one (soe.final_alpha, exact.final_alpha)

Output: _outputs/soe/<stage>.json

Usage:
    uv run python numerics/soe.py --stage weights
    uv run python numerics/soe.py --stage selftest
    uv run python numerics/soe.py --stage paths
    uv run python numerics/soe.py --stage timing
    uv run python numerics/soe.py --stage train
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

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from nfsde import TimeInvNet, adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402
from toy_sanity import CosDrift, SinDiffusion  # noqa: E402

OUT = CODE_DIR / "_outputs" / "soe"

# Configuration of Appendix B.4: K nodes on [a/T, b/h], p exact recent weights.
CFG = {"K": 16, "a": 0.1, "b": 5.0, "p": 2, "T": 1.0}

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time()-T0:8.1f}s] {msg}", flush=True)


# =============================================================================
# Exact weights (numpy float64 / torch differentiable versions).
# =============================================================================
def exact_weights_np(alpha: float, N: int, h: float):
    i = np.arange(N, dtype=np.float64)
    w_mu = h ** alpha * ((i + 1) ** alpha - i ** alpha) / math.gamma(alpha + 1)
    w_sig = h ** (alpha - 0.5) * (i + 1) ** (alpha - 1) / math.gamma(alpha)
    return w_mu, w_sig


def exact_weights_torch(alpha: torch.Tensor, N: int, h: float):
    """Differentiable in alpha. Avoids the 0**alpha autograd NaN at i=0."""
    dt, dev = alpha.dtype, alpha.device
    ip = torch.arange(1, N + 1, dtype=dt, device=dev)          # 1..N
    pow_ip = ip ** alpha                                        # (i+1)^a, i=0..N-1
    pow_i = torch.cat([torch.zeros(1, dtype=dt, device=dev), pow_ip[:-1]])
    ga = torch.lgamma(alpha).exp()
    ga1 = torch.lgamma(alpha + 1).exp()
    w_mu = (h ** alpha) * (pow_ip - pow_i) / ga1
    w_sig = (h ** (alpha - 0.5)) * ip ** (alpha - 1) / ga
    return w_mu, w_sig


# =============================================================================
# Nodes + coefficients.
# =============================================================================
def make_nodes(K: int, lam_min: float, lam_max: float):
    """K fixed log-spaced nodes on [lam_min, lam_max]."""
    u = np.linspace(math.log(lam_min), math.log(lam_max), K)
    return np.exp(u)


def weight_errors_np(alpha, N, h, lam, p):
    """Max relative error of the SOE-reconstructed weights over i in [p, N-1]."""
    w_mu, w_sig = exact_weights_np(alpha, N, h)
    i = np.arange(p, N, dtype=np.float64)
    E = np.exp(-np.outer(i * h, lam))
    ones = np.ones(N - p)
    d_mu = np.linalg.lstsq(E / w_mu[p:, None], ones, rcond=None)[0]
    d_sig = np.linalg.lstsq(E / w_sig[p:, None], ones, rcond=None)[0]
    err_mu = np.max(np.abs(E @ d_mu - w_mu[p:]) / w_mu[p:])
    err_sig = np.max(np.abs(E @ d_sig - w_sig[p:]) / w_sig[p:])
    return float(err_mu), float(err_sig)


# =============================================================================
# Torch coefficient pipeline (differentiable in alpha; float64 internally).
# =============================================================================
def torch_coeffs(u_alpha: torch.Tensor, N: int, h: float, cfg: dict, device):
    """Returns (w_mu_local, w_sig_local, d_mu, d_sig, r) in float64.

    All quantities are differentiable functions of u_alpha; the nodes are
    fixed buffers (no alpha dependence).
    """
    p = cfg["p"]
    alpha = (0.5 + 0.5 * torch.sigmoid(u_alpha)).to(torch.float64)
    lam_np = make_nodes(cfg["K"], cfg["a"] / cfg["T"], cfg["b"] / h)
    lam = torch.tensor(lam_np, dtype=torch.float64, device=device)
    r = torch.exp(-lam * h)

    w_mu_full, w_sig_full = exact_weights_torch(alpha, N, h)
    w_mu_local, w_sig_local = w_mu_full[:p], w_sig_full[:p]

    # Relative-error least squares at the fixed nodes (differentiable QR solve).
    i = torch.arange(p, N, dtype=torch.float64, device=device)
    E = torch.exp(-torch.outer(i * h, lam))     # fixed (no grad)
    ones = torch.ones(N - p, dtype=torch.float64, device=device)
    ds = []
    for w in (w_mu_full, w_sig_full):
        A = E / w[p:, None]
        Q, R = torch.linalg.qr(A)
        rhs = (Q.transpose(-1, -2) @ ones).unsqueeze(-1)
        d = torch.linalg.solve_triangular(R, rhs, upper=True).squeeze(-1)
        ds.append(d)
    d_mu, d_sig = ds
    return w_mu_local, w_sig_local, d_mu, d_sig, r


# =============================================================================
# Forward solvers.
# =============================================================================
def exact_forward(mu_net, sigma_net, t, h, x0, Z, u_alpha):
    """Standalone replica of FSDEAdjoint.forward (any dtype, no ctx)."""
    B, D = x0.shape
    device, dtype = x0.device, x0.dtype
    N = Z.shape[1]
    alpha = 0.5 + 0.5 * torch.sigmoid(u_alpha)
    gamma_alpha = torch.lgamma(alpha).exp()
    gamma_alpha_plus1 = torch.lgamma(alpha + 1).exp()
    i = torch.arange(N, dtype=dtype, device=device)
    weights_drift = (h ** alpha) * ((i + 1) ** alpha - i ** alpha) / gamma_alpha_plus1
    weights_diffusion = (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / gamma_alpha

    Y = torch.zeros(B, N + 1, D, device=device, dtype=dtype)
    Y[:, 0, :] = x0
    mu_cache = torch.zeros(B, N, D, device=device, dtype=dtype)
    sigma_cache = torch.zeros(B, N, D, device=device, dtype=dtype)
    for j in range(N):
        mu_cache[:, j, :] = mu_net(t[j], Y[:, j, :])
        sigma_cache[:, j, :] = sigma_net(t[j], Y[:, j, :]) * Z[:, j, :]
        drift_sum = torch.sum(
            weights_drift[: j + 1].flip(dims=[0]).view(1, -1, 1)
            * mu_cache[:, : j + 1, :], dim=1)
        diffusion_sum = torch.sum(
            weights_diffusion[: j + 1].flip(dims=[0]).view(1, -1, 1)
            * sigma_cache[:, : j + 1, :], dim=1)
        Y[:, j + 1, :] = x0 + drift_sum + diffusion_sum
    return Y


def soe_forward(mu_net, sigma_net, t, h, x0, Z, u_alpha, cfg=CFG):
    """O(N K) SOE forward. Differentiable via plain autograd.

    cfg: dict(K, a, b, p, T). Nodes lam_k are fixed; coefficients are
    (differentiable) functions of alpha.
    """
    B, D = x0.shape
    device, dtype = x0.device, x0.dtype
    N = Z.shape[1]
    p = cfg["p"]
    hf = float(h)

    w_mu_loc64, w_sig_loc64, d_mu64, d_sig64, r64 = torch_coeffs(
        u_alpha, N, hf, cfg, device)
    w_mu_loc = w_mu_loc64.to(dtype)
    w_sig_loc = w_sig_loc64.to(dtype)
    d_mu = d_mu64.to(dtype).view(1, -1, 1)
    d_sig = d_sig64.to(dtype).view(1, -1, 1)
    r = r64.to(dtype).view(1, -1, 1)
    rp = (r64 ** p).to(dtype).view(1, -1, 1)

    K = cfg["K"]
    A_mu = torch.zeros(B, K, D, device=device, dtype=dtype)
    A_sig = torch.zeros(B, K, D, device=device, dtype=dtype)
    v_mu: list = [None] * N
    v_sig: list = [None] * N
    y = x0
    Ys = [x0]
    for j in range(N):
        vm = mu_net(t[j], y)
        vs = sigma_net(t[j], y) * Z[:, j, :]
        v_mu[j] = vm
        v_sig[j] = vs
        conv = w_mu_loc[0] * vm + w_sig_loc[0] * vs
        for m in range(1, min(j, p - 1) + 1):
            conv = conv + w_mu_loc[m] * v_mu[j - m] + w_sig_loc[m] * v_sig[j - m]
        if j >= p:
            A_mu = r * A_mu + rp * v_mu[j - p].unsqueeze(1)
            A_sig = r * A_sig + rp * v_sig[j - p].unsqueeze(1)
            conv = conv + (d_mu * A_mu).sum(dim=1) + (d_sig * A_sig).sum(dim=1)
        y = x0 + conv
        Ys.append(y)
    return torch.stack(Ys, dim=1)


# =============================================================================
# Stage: weights -- relative error of the SOE weights at N = 4096.
# =============================================================================
ALPHAS = [0.55, 0.6, 0.75, 0.9]


def run_weights():
    N, T = 4096, CFG["T"]
    h = T / N
    lam = make_nodes(CFG["K"], CFG["a"] / T, CFG["b"] / h)
    per_alpha = {}
    for al in ALPHAS:
        em, es = weight_errors_np(al, N, h, lam, CFG["p"])
        per_alpha[str(al)] = {"drift": em, "diff": es}
        log(f"weights alpha={al}: drift {em:.3e}  diffusion {es:.3e}")
    worst = max(max(v.values()) for v in per_alpha.values())
    out = {"N": N, "T": T, "h": h, "cfg": CFG, "per_alpha": per_alpha,
           "max_rel_err": worst}
    log(f"weights max relative error {worst:.3e}")
    with open(OUT / "weights.json", "w") as f:
        json.dump(out, f, indent=1)
    log("weights written")


# =============================================================================
# Stage: selftest.
# =============================================================================
def run_selftest():
    """Autograd alpha-gradient through the SOE forward vs a central difference."""
    res = {}
    B, N = 16, 50
    hh = torch.tensor(1.0 / N, dtype=torch.float64)
    t = torch.linspace(0, 1, N + 1, dtype=torch.float64)
    x0 = torch.zeros(B, 1, dtype=torch.float64)
    torch.manual_seed(11)
    Z = torch.randn(B, N, 1, dtype=torch.float64)
    mu, sig = CosDrift(), SinDiffusion()

    def loss_at(uv, grad=False):
        u = torch.tensor(uv, dtype=torch.float64, requires_grad=grad)
        Y = soe_forward(mu, sig, t, hh, x0, Z, u)
        L = Y.pow(2).mean()
        if grad:
            L.backward()
            return L.item(), u.grad.item()
        return L.item(), None

    u0 = alpha_to_u(0.7)
    _, g_auto = loss_at(u0, grad=True)
    eps = 1e-5
    lp, _ = loss_at(u0 + eps)
    lm, _ = loss_at(u0 - eps)
    g_fd = (lp - lm) / (2 * eps)
    rel = abs(g_auto - g_fd) / max(abs(g_fd), 1e-12)
    res["alpha_grad_rel_diff"] = rel
    log(f"selftest alpha-grad autograd vs FD: auto {g_auto:.8e} fd {g_fd:.8e} "
        f"rel {rel:.2e}")
    assert rel < 1e-5

    with open(OUT / "selftest.json", "w") as f:
        json.dump(res, f, indent=1)
    log("selftest written")


# =============================================================================
# Stage: paths -- path agreement.
# =============================================================================
def w1(x: torch.Tensor, y: torch.Tensor) -> float:
    return (x.flatten().sort()[0] - y.flatten().sort()[0]).abs().mean().item()


def run_paths():
    torch.manual_seed(123)
    B, alpha = 1024, 0.75
    u = torch.tensor(alpha_to_u(alpha), dtype=torch.float64)
    mu, sig = CosDrift(), SinDiffusion()
    out = {"B": B, "alpha": alpha, "dtype": "float64", "cfg": CFG}
    N = 100
    hh = torch.tensor(1.0 / N, dtype=torch.float64)
    t = torch.linspace(0, 1, N + 1, dtype=torch.float64)
    x0 = torch.zeros(B, 1, dtype=torch.float64)
    Z = torch.randn(B, N, 1, dtype=torch.float64)
    with torch.no_grad():
        Y_ex = exact_forward(mu, sig, t, hh, x0, Z, u)
        Y_soe = soe_forward(mu, sig, t, hh, x0, Z, u)
    max_abs = (Y_ex - Y_soe).abs().max().item()
    # Monte Carlo floor: terminal W1 between two exact runs with independent noise
    floors = []
    for _ in range(5):
        Za = torch.randn(B, N, 1, dtype=torch.float64)
        Zb = torch.randn(B, N, 1, dtype=torch.float64)
        with torch.no_grad():
            Ya = exact_forward(mu, sig, t, hh, x0, Za, u)
            Yb = exact_forward(mu, sig, t, hh, x0, Zb, u)
        floors.append(w1(Ya[:, -1], Yb[:, -1]))
    out[f"N{N}"] = {"max_abs_dev": max_abs, "w1_floor_mean": float(np.mean(floors))}
    log(f"paths N={N}: max_abs {max_abs:.3e}  floor {np.mean(floors):.3e}")
    with open(OUT / "paths.json", "w") as f:
        json.dump(out, f, indent=1)
    log("paths written")


# =============================================================================
# Stage: timing -- CPU single-thread timing.
# =============================================================================
def run_timing():
    torch.set_num_threads(1)
    B, hid = 64, 16
    torch.manual_seed(5)
    mu = TimeInvNet(1, hid, 1)
    sig = TimeInvNet(1, hid, 1)
    Ns = [128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    u = torch.tensor(alpha_to_u(0.75))

    def reps_for(N):
        return 3 if N <= 2048 else (2 if N <= 8192 else 1)

    # warmup
    for _ in range(2):
        N = 128
        hh = torch.tensor(1.0 / N)
        t = torch.linspace(0, 1, N + 1)
        Z = torch.randn(B, N, 1)
        x0 = torch.zeros(B, 1)
        with torch.no_grad():
            exact_forward(mu, sig, t, hh, x0, Z, u)
            soe_forward(mu, sig, t, hh, x0, Z, u)

    exact_s, soe_s = [], []
    for N in Ns:
        hh = torch.tensor(1.0 / N)
        t = torch.linspace(0, 1, N + 1)
        Z = torch.randn(B, N, 1)
        x0 = torch.zeros(B, 1)
        te, ts = [], []
        for _ in range(reps_for(N)):
            with torch.no_grad():
                t0 = time.perf_counter()
                exact_forward(mu, sig, t, hh, x0, Z, u)
                te.append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                soe_forward(mu, sig, t, hh, x0, Z, u)
                ts.append(time.perf_counter() - t0)
        exact_s.append(min(te))
        soe_s.append(min(ts))
        log(f"timing N={N:6d}: exact {min(te):9.3f}s  soe {min(ts):8.3f}s  "
            f"ratio {min(te)/min(ts):6.1f}x")

    def slope(xs, ys, tail):
        lx, ly = np.log2(xs[-tail:]), np.log2(ys[-tail:])
        return float(np.polyfit(lx, ly, 1)[0])

    out = {
        "device": "cpu", "torch_threads": 1, "B": B, "hidden": hid,
        "K": CFG["K"], "Ns": Ns, "exact_s": exact_s, "soe_s": soe_s,
        "slope_exact_tail4": slope(Ns, exact_s, 4),
        "slope_soe_tail4": slope(Ns, soe_s, 4),
    }
    log(f"timing exponents over N = {Ns[-4]}..{Ns[-1]}: exact "
        f"{out['slope_exact_tail4']:.2f}, soe {out['slope_soe_tail4']:.2f}")

    with open(OUT / "timing.json", "w") as f:
        json.dump(out, f, indent=1)
    log("timing written")


# =============================================================================
# Stage: train -- end-to-end toy alpha recovery.
# =============================================================================
def train_toy(solver: str, device, T=1.0, N=100, B=1024,
              true_alpha=0.75, init_alpha=0.55, lr_net=5e-3, lr_alpha=2e-2,
              epochs=2000, seed=0):
    """Replicates toy_sanity.run with a switchable forward solver."""
    torch.manual_seed(seed)
    h = torch.tensor(T / N, device=device)
    t = torch.linspace(0, T, N + 1, device=device)
    x0 = torch.zeros(B, 1, device=device)

    mu_true, sig_true = CosDrift().to(device), SinDiffusion().to(device)
    u_true = torch.tensor(alpha_to_u(true_alpha), device=device)
    Z_truth = torch.randn(B, N, 1, device=device)
    with torch.no_grad():
        Y_truth = adjoint_solve(mu_true, sig_true, t, h, x0, Z_truth, u_true)
    Yt_sorted, _ = Y_truth.sort(dim=0)

    mu_net = TimeInvNet(1, 64, 1).to(device)
    sig_net = TimeInvNet(1, 64, 1).to(device)
    u_alpha = torch.tensor(alpha_to_u(init_alpha), device=device,
                           requires_grad=True)
    optim = torch.optim.Adam([
        {"params": list(mu_net.parameters()) + list(sig_net.parameters()),
         "lr": lr_net},
        {"params": [u_alpha], "lr": lr_alpha},
    ])

    losses, alphas = [], []
    for step in range(epochs):
        Z = torch.randn(B, N, 1, device=device)
        if solver == "exact":
            Y = adjoint_solve(mu_net, sig_net, t, h, x0, Z, u_alpha)
        else:
            Y = soe_forward(mu_net, sig_net, t, h, x0, Z, u_alpha)
        Yp_sorted, _ = Y.sort(dim=0)
        loss = (Yp_sorted - Yt_sorted).abs().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(loss.item())
        alphas.append(u_to_alpha(u_alpha).item())
        if (step + 1) % 200 == 0:
            log(f"train [{solver}] step {step+1:4d} loss={loss.item():.4f} "
                f"alpha={alphas[-1]:.4f}")
    return losses, alphas


def run_train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"train device: {device}")
    out = {"device": str(device), "cfg": CFG, "epochs": 2000, "N": 100,
           "B": 1024, "init_alpha": 0.55, "true_alpha": 0.75, "seed": 0}
    for solver in ("soe", "exact"):
        losses, alphas = train_toy(solver, device)
        out[solver] = {"final_alpha": alphas[-1], "alphas": alphas, "losses": losses}
        log(f"train [{solver}] final alpha {alphas[-1]:.4f}")
    with open(OUT / "train.json", "w") as f:
        json.dump(out, f, indent=1)
    log("train written")


# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["weights", "selftest", "paths", "timing", "train"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"stage {args.stage} start "
        f"(torch {torch.__version__}, cuda avail {torch.cuda.is_available()})")
    {"weights": run_weights, "selftest": run_selftest, "paths": run_paths,
     "timing": run_timing, "train": run_train}[args.stage]()
    log(f"stage {args.stage} done")
