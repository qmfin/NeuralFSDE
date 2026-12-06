"""
Empirical strong-convergence order of the Euler-Maruyama solver (fractional
Euler-Maruyama, left-point diffusion rule), for Appendix B.2 "Strong
Convergence of the Euler-Maruyama Scheme" (Figure 6), on the toy dynamics

    Caputo-D^alpha X = cos(X) + sin(X) dW/dt,  X(0)=0, on [0,1].

Protocol
--------
* Fixed fine Brownian path: N_fine = 8192 standard-normal increments Z_fine.
* Coarsen by summation: Z_N[j] = sum(block)/sqrt(block), block = N_fine/N,
  so sqrt(dt_N) Z_N reproduces the same Brownian increments exactly.
* EM solve at each N in {64,...,2048} with the SAME underlying noise.
* Strong error E|X_N(T) - X_fine(T)| over B = 4096 paths, float64.
* Per alpha in {0.55, 0.6, 0.75, 0.9}:
    - naive log-log slope of err vs dt (order estimate; upper bracket),
    - reference-corrected fit err = C (dt^p - dt_ref^p) (grid search on p,
      closed-form C in log space; lower bracket) -- corrects the
      self-convergence bias that matters when the true order is small
      (the regime alpha -> 1/2),
    - drift-only control (sigma = 0, deterministic, B=1) isolating the
      deterministic quadrature order.

Output: _outputs/convergence/convergence_results.json: per alpha, under
"stochastic" and "drift_only", the strong errors "errs" at N = 64..2048, the
naive order (upper bracket) and the reference-corrected order (lower bracket).

Usage:
    uv run python numerics/convergence.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

NUM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(NUM_DIR))

from pece import CosDrift, SinDiffusion, ZeroDiffusion, em_solve  # noqa: E402

OUT_DIR = NUM_DIR.parent / "_outputs" / "convergence"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float64

T = 1.0
N_FINE = 8192
NS = [64, 128, 256, 512, 1024, 2048]
ALPHAS = [0.55, 0.6, 0.75, 0.9]
B = 4096
SEED = 7


def fit_naive(dts, errs):
    """Least-squares slope of log err vs log dt (slope = order)."""
    p = np.polyfit(np.log(dts), np.log(errs), 1)
    return float(p[0]), float(p[1])


def fit_ref_corrected(dts, errs, dt_ref):
    """Fit err = C (dt^p - dt_ref^p); grid on p, closed-form C in log space."""
    dts = np.asarray(dts, dtype=float)
    le = np.log(np.asarray(errs, dtype=float))
    best = (None, None, np.inf)
    for p in np.arange(0.001, 1.5005, 0.001):
        basis = dts ** p - dt_ref ** p
        lb = np.log(basis)
        logC = float(np.mean(le - lb))
        sse = float(np.sum((logC + lb - le) ** 2))
        if sse < best[2]:
            best = (float(p), math.exp(logC), sse)
    return best  # (p, C, sse)


def run_alpha(a: float, mu, sigma, Z_fine, x0, tag: str):
    t_fine = torch.linspace(0, T, N_FINE + 1, device=DEVICE, dtype=DTYPE)
    tic = time.time()
    X_fine = em_solve(mu, sigma, t_fine, T / N_FINE, x0, Z_fine, a)
    fine_T = X_fine[:, -1]
    t_solve = time.time() - tic

    errs, ses = [], []
    for N in NS:
        block = N_FINE // N
        Zc = Z_fine.view(x0.shape[0], N, block, 1).sum(dim=2) / math.sqrt(block)
        t_c = torch.linspace(0, T, N + 1, device=DEVICE, dtype=DTYPE)
        X_N = em_solve(mu, sigma, t_c, T / N, x0, Zc, a)
        diff = (X_N[:, -1] - fine_T).abs()
        errs.append(diff.mean().item())
        ses.append((diff.std() / math.sqrt(diff.numel())).item()
                   if diff.numel() > 1 else 0.0)
        print(f"  [{tag}] alpha={a} N={N:5d}: err={errs[-1]:.4e} (se {ses[-1]:.1e})",
              flush=True)

    dts = [T / N for N in NS]
    slope, intercept = fit_naive(dts, errs)
    p_corr, C_corr, sse = fit_ref_corrected(dts, errs, T / N_FINE)
    print(f"  [{tag}] alpha={a}: naive order={slope:.3f}, "
          f"ref-corrected order={p_corr:.3f} (fine solve {t_solve:.1f}s)", flush=True)
    return {"errs": errs, "mc_se": ses, "naive_order": slope,
            "naive_intercept": intercept, "ref_corrected_order": p_corr,
            "ref_corrected_C": C_corr, "fit_sse": sse}


def main():
    torch.manual_seed(SEED)
    mu, sig, zsig = CosDrift(), SinDiffusion(), ZeroDiffusion()
    print(f"Device {DEVICE}, dtype float64, B={B}, N_fine={N_FINE}", flush=True)

    results = {"config": {"T": T, "N_fine": N_FINE, "Ns": NS, "alphas": ALPHAS,
                          "B": B, "seed": SEED, "device": str(DEVICE),
                          "dtype": "float64", "scheme": "EM (left-point diffusion)",
                          "noise": "fixed fine Brownian path, coarsened by summation"},
               "stochastic": {}, "drift_only": {}}

    x0 = torch.zeros(B, 1, device=DEVICE, dtype=DTYPE)
    Z_fine = torch.randn(B, N_FINE, 1, device=DEVICE, dtype=DTYPE)
    for a in ALPHAS:
        results["stochastic"][str(a)] = run_alpha(a, mu, sig, Z_fine, x0, "stoch")
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # drift-only control: deterministic, one path suffices
    x0d = torch.zeros(1, 1, device=DEVICE, dtype=DTYPE)
    Z_d = torch.zeros(1, N_FINE, 1, device=DEVICE, dtype=DTYPE)
    for a in ALPHAS:
        results["drift_only"][str(a)] = run_alpha(a, mu, zsig, Z_d, x0d, "drift")
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "convergence_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {OUT_DIR / 'convergence_results.json'}")


if __name__ == "__main__":
    main()
