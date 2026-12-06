"""
Sensitivity of the toy α-recovery to the initialisation of α, for Appendix A.1
"Toy α-Initialisation Sensitivity" (Table 4, Figure 5).

Repeats the toy training of toy_sanity.py (truth cos drift, sin diffusion,
α = 0.75, X(0) = 0, N = 100 steps on [0, 1], B = 1024 paths; time-invariant
MLP heads; per-timestep 1-Wasserstein loss; 2000 Adam steps with learning
rates 5e-3 for the networks and 2e-2 for u_α) at five initialisations
α_init ∈ {0.55, 0.65, 0.75, 0.85, 0.95}, three seeds each (15 runs).

Unlike toy_sanity.py, the truth paths are drawn from a dedicated generator
(seed 2026), so all 15 runs fit the same truth sample; the run seed sets the
network initialisation and the training noise. The recovered α̂ of a run is the
mean of α over its last 100 training steps, and likewise its final loss.

Output: _outputs/alpha_init_sensitivity/alpha_init.json: per-run α̂ and loss;
per initialisation the mean, standard deviation (over the three seeds) and range
of α̂ and the mean final loss (Table 4); and the 15 α trajectories (Figure 5).

Usage:
    uv run python alpha_init_sensitivity.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
OUT_DIR = CODE_DIR / "_outputs" / "alpha_init_sensitivity"

from nfsde import TimeInvNet, adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402
from toy_sanity import CosDrift, SinDiffusion  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TRUE_ALPHA = 0.75
TRUTH_SEED = 2026
INITS = [0.55, 0.65, 0.75, 0.85, 0.95]
SEEDS = [0, 1, 2]


def train_one(init_alpha: float, seed: int, epochs: int = 2000,
              T: float = 1.0, N: int = 100, B: int = 1024,
              lr_net: float = 5e-3, lr_alpha: float = 2e-2) -> dict:
    torch.manual_seed(seed)

    h = torch.tensor(T / N, device=DEVICE)
    t = torch.linspace(0, T, N + 1, device=DEVICE)
    x0 = torch.zeros(B, 1, device=DEVICE)

    # Truth (fixed across runs since seed-dependent noise affects only training Z).
    g = torch.Generator(device=DEVICE).manual_seed(TRUTH_SEED)
    mu_true = CosDrift().to(DEVICE)
    sig_true = SinDiffusion().to(DEVICE)
    u_true = torch.tensor(alpha_to_u(TRUE_ALPHA), device=DEVICE)
    Z_truth = torch.randn(B, N, 1, device=DEVICE, generator=g)
    with torch.no_grad():
        Y_truth = adjoint_solve(mu_true, sig_true, t, h, x0, Z_truth, u_true)
    Yt_sorted, _ = Y_truth.sort(dim=0)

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

        losses.append(float(loss.item()))
        alphas.append(float(u_to_alpha(u_alpha).item()))

    elapsed = time.time() - t0
    last_n = 100                      # α̂ and loss: means over the last 100 steps
    final_alpha = float(np.mean(alphas[-last_n:]))
    final_loss = float(np.mean(losses[-last_n:]))
    return {
        "init_alpha": init_alpha,
        "seed": seed,
        "epochs": epochs,
        "final_alpha": final_alpha,
        "final_loss": final_loss,
        "alpha_traj": alphas,
        "loss_traj": losses,
        "elapsed_sec": elapsed,
    }


def summarise(results: list[dict]) -> dict:
    """Mean / std / range of α̂ and the mean final loss over seeds, per α_init."""
    by_init: dict = {}
    for r in results:
        ki = round(r["init_alpha"], 2)
        by_init.setdefault(ki, []).append(r)
    summary = {}
    for ki, rs in sorted(by_init.items()):
        finals = [r["final_alpha"] for r in rs]
        losses = [r["final_loss"] for r in rs]
        summary[str(ki)] = {
            "n": len(rs),
            "alpha_mean": float(np.mean(finals)),
            "alpha_std":  float(np.std(finals, ddof=1)) if len(finals) > 1 else float("nan"),
            "alpha_min":  float(np.min(finals)),
            "alpha_max":  float(np.max(finals)),
            "loss_mean":  float(np.mean(losses)),
        }
    return summary


def main():
    argparse.ArgumentParser(description="Appendix A.1: alpha-initialisation "
                            "sensitivity of the toy (15 runs).").parse_args()

    inits = INITS
    print(f"Using device: {DEVICE}")
    print(f"Sweep: {len(inits)} inits × {len(SEEDS)} seeds × 2000 epochs")

    results = []
    t_global = time.time()
    for init_alpha in inits:
        for seed in SEEDS:
            print(f"\n[run] α_init={init_alpha:.2f} seed={seed}")
            r = train_one(init_alpha, seed)
            print(f"      final α̂={r['final_alpha']:.4f}  loss={r['final_loss']:.4f}  "
                  f"({r['elapsed_sec']:.1f}s)")
            results.append(r)

    print(f"\nTotal wall: {time.time() - t_global:.1f}s")

    summary = summarise(results)
    print("\n=== Summary ===")
    for ki, s in sorted(summary.items(), key=lambda kv: float(kv[0])):
        print(f"  α_init={float(ki):.2f}  "
              f"α̂={s['alpha_mean']:.4f}±{s['alpha_std']:.4f}  "
              f"range [{s['alpha_min']:.4f}, {s['alpha_max']:.4f}]  "
              f"loss={s['loss_mean']:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "alpha_init.json"
    json_path.write_text(json.dumps({
        "true_alpha": TRUE_ALPHA,
        "summary": summary,
        "runs": [{k: v for k, v in r.items() if k not in ("alpha_traj", "loss_traj")}
                 for r in results],
        "trajectories": [{"init_alpha": r["init_alpha"], "seed": r["seed"],
                          "alpha_traj": r["alpha_traj"]}
                         for r in results],
    }, indent=2))
    print(f"\nSaved {json_path}")


if __name__ == "__main__":
    main()
