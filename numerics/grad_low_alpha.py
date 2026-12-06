"""
Adjoint-vs-autograd gradient agreement near the lower edge alpha -> 1/2, for
Appendix B.5 "Adjoint Gradients Near alpha=1/2".

benchmark.py verifies the adjoint gradients for alpha in [0.63, 0.98]. This
check repeats the comparison at alpha in {0.55, 0.58, 0.60}: adjoint_solve
(the discrete adjoint of nfsde.py) against a pure-autograd replica of the same
Euler-Maruyama forward, plus a central finite difference on the u_alpha
gradient.

Setup: B=64 paths, N=100 steps on [0, 1], D=2, time-invariant MLP heads
(hidden 64), float32 on CPU, seed 0; loss = mean(X_T^2) + mean(X^2).
Relative difference of two gradient tensors = max|a - b| / max(max|a|, max|b|);
for the network parameters the maximum over parameter tensors is reported.

Output: _outputs/grad_low_alpha/grad_low_alpha.json

Usage:
    uv run python numerics/grad_low_alpha.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from nfsde import TimeInvNet, adjoint_solve, alpha_to_u  # noqa: E402

OUT_DIR = CODE_DIR / "_outputs" / "grad_low_alpha"
ALPHAS = [0.55, 0.58, 0.60]


def autograd_forward(mu_net, sigma_net, t, h, x0, Z, u_alpha):
    """Autograd-safe replica of FSDEAdjoint.forward (list + stack instead of
    in-place writes, so PyTorch autograd can differentiate it)."""
    B, D = x0.shape
    N = Z.shape[1]
    dtype = x0.dtype
    alpha = 0.5 + 0.5 * torch.sigmoid(u_alpha)
    gamma_alpha = torch.lgamma(alpha).exp()
    gamma_alpha_plus1 = torch.lgamma(alpha + 1).exp()
    i = torch.arange(N, dtype=dtype)
    wd = (h ** alpha) * ((i + 1) ** alpha - i ** alpha) / gamma_alpha_plus1
    ww = (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / gamma_alpha
    Ys = [x0]
    mus, sigs = [], []
    for j in range(N):
        yj = Ys[j]
        mus.append(mu_net(t[j], yj))
        sigs.append(sigma_net(t[j], yj) * Z[:, j, :])
        mu_stack = torch.stack(mus, dim=1)
        sig_stack = torch.stack(sigs, dim=1)
        drift = (wd[: j + 1].flip(0).view(1, -1, 1) * mu_stack).sum(1)
        diff = (ww[: j + 1].flip(0).view(1, -1, 1) * sig_stack).sum(1)
        Ys.append(x0 + drift + diff)
    return torch.stack(Ys, dim=1)


def loss_of(Y):
    return (Y[:, -1, :] ** 2).mean() + Y.pow(2).mean()


def rel(a, b):
    a = a if torch.is_tensor(a) else torch.tensor(a)
    b = b if torch.is_tensor(b) else torch.tensor(b)
    denom = max(a.abs().max().item(), b.abs().max().item(), 1e-12)
    return ((a - b).abs().max() / denom).item()


def main():
    torch.manual_seed(0)
    B, N, D, HID = 64, 100, 2, 64
    h = torch.tensor(1.0 / N)
    t = torch.linspace(0, 1, N + 1)

    mu = TimeInvNet(D, HID, D)
    sig = TimeInvNet(D, HID, D)
    x0_base = 0.1 * torch.randn(B, D)
    Z = torch.randn(B, N, D)

    def grads(solver, u_val, x0_rg):
        for p in mu.parameters():
            p.grad = None
        for p in sig.parameters():
            p.grad = None
        u = torch.tensor(u_val, requires_grad=True)
        x0 = x0_rg.clone().requires_grad_(True)
        Y = solver(mu, sig, t, h, x0, Z, u)
        L = loss_of(Y)
        L.backward()
        return {"u": u.grad.item(), "x0": x0.grad.clone(),
                "mu": [p.grad.clone() for p in mu.parameters()],
                "sig": [p.grad.clone() for p in sig.parameters()],
                "L": L.item()}

    out = {"config": {"B": B, "N": N, "D": D, "hidden": HID, "dtype": "float32",
                      "loss": "terminal^2.mean + traj^2.mean", "seed": 0}}
    with torch.no_grad():
        u55 = torch.tensor(alpha_to_u(0.55))
        fwd_err = (adjoint_solve(mu, sig, t, h, x0_base, Z, u55)
                   - autograd_forward(mu, sig, t, h, x0_base, Z, u55)).abs().max().item()
    out["forward_agreement_maxabs_at_0.55"] = fwd_err
    print(f"forward agreement adjoint_solve vs autograd replica at alpha=0.55: "
          f"max abs {fwd_err:.2e}")

    for alpha in ALPHAS:
        u_val = alpha_to_u(alpha)
        ga = grads(adjoint_solve, u_val, x0_base)
        gb = grads(autograd_forward, u_val, x0_base)
        # central FD on u through the pure-autograd forward (no grad)
        eps = 1e-3
        with torch.no_grad():
            Lp = loss_of(autograd_forward(mu, sig, t, h, x0_base, Z, torch.tensor(u_val + eps)))
            Lm = loss_of(autograd_forward(mu, sig, t, h, x0_base, Z, torch.tensor(u_val - eps)))
        fd = (Lp - Lm).item() / (2 * eps)
        res = {
            "loss_adjoint": ga["L"], "loss_autograd": gb["L"],
            "rel_u_grad": rel(ga["u"], gb["u"]),
            "rel_x0_grad": rel(ga["x0"], gb["x0"]),
            "rel_mu_grads_max": max(rel(a, b) for a, b in zip(ga["mu"], gb["mu"])),
            "rel_sig_grads_max": max(rel(a, b) for a, b in zip(ga["sig"], gb["sig"])),
            "u_grad_adjoint": ga["u"], "u_grad_fd": fd,
            "rel_u_grad_vs_fd": rel(ga["u"], fd),
        }
        out[f"alpha_{alpha}"] = res
        print(f"alpha={alpha}: rel diffs adjoint-vs-autograd  u={res['rel_u_grad']:.2e}  "
              f"x0={res['rel_x0_grad']:.2e}  mu={res['rel_mu_grads_max']:.2e}  "
              f"sig={res['rel_sig_grads_max']:.2e}  | u-grad vs FD={res['rel_u_grad_vs_fd']:.2e}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "grad_low_alpha.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
