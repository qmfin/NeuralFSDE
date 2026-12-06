"""
Simulate truth paths of Bonyah's stochastic fractional COVID-19 model for the
synthetic χ-recovery study (Appendix C.3): the Caputo FSDE with the
compartmental drift of their Eq. (7), the diffusion of their Eq. (9) with all
ten noise intensities equal, five independent Brownian drivers and the
initial state (S_c, E, I, A, T) = (10, 1, 1, 2, 1) read off their Fig. 2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))

from nfsde import adjoint_solve, alpha_to_u  # noqa: E402

from model import CovidParams, TruthDrift, TruthDiffusion, DIM, K_NOISE  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def default_x0(B: int, device=None) -> torch.Tensor:
    """Initial state (10, 1, 1, 2, 1) repeated over B paths."""
    x0 = torch.tensor(
        [10.0, 1.0, 1.0, 2.0, 1.0],
        device=device, dtype=torch.float32,
    ).expand(B, DIM).clone()
    return x0


def simulate(params: CovidParams, alpha: float, Lambda_scalar: float,
             T: float, N: int, B: int, seed: int,
             device: torch.device = DEVICE) -> dict:
    """B truth paths on N steps over [0, T] with fractional order ``alpha``.

    Returns {"Y": (B, N+1, 5) paths, "t": (N+1,) time grid}.
    """
    torch.manual_seed(seed)

    h = torch.tensor(T / N, device=device, dtype=torch.float32)
    t = torch.linspace(0, T, N + 1, device=device, dtype=torch.float32)

    mu_truth = TruthDrift(params).to(device)
    sig_truth = TruthDiffusion(Lambda_scalar=Lambda_scalar).to(device)
    u_alpha = torch.tensor(alpha_to_u(alpha), device=device, dtype=torch.float32)

    x0 = default_x0(B, device=device)
    Z = torch.randn(B, N, K_NOISE, device=device)  # one driver per compartment
    with torch.no_grad():
        Y = adjoint_solve(mu_truth, sig_truth, t, h, x0, Z, u_alpha)
    return {"Y": Y, "t": t}
