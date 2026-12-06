"""
Model configurations on Bonyah's five-compartment state (Section 4.2 and
Appendix C.3). All use the Caputo solver ``nfsde.adjoint_solve`` with five
independent Brownian drivers, one per compartment:

    parametric_fsde : Bonyah's compartmental drift (their Eq. 7) with 10
                      learnable rate scalars (Π, β, μ, θ1, θ2, σ, α_T, ν1,
                      ν2, ρ), the Atangana-Seda diffusion (their Eq. 9) with
                      10 learnable noise intensities Λ, learnable χ: the
                      Parametric FSDE.
    hybrid          : Bonyah's drift with 10 learnable rate scalars, a neural
                      diffusion σ_φ (5 → 5 MLP), learnable χ.
    full_neural     : neural drift μ_θ and neural diffusion σ_φ, learnable χ.
    neural_sde      : as full_neural with χ = 1 (the 5-D Neural SDE).

The synthetic study (Appendix C.3) builds all four with ``make_model``. The
real-data Parametric FSDE (``train_real_window.py``) builds its drift and
diffusion with ``make_parametric_drift`` and ``make_structured_diffusion``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nfsde import TimeInvNet  # noqa: E402

from model import (  # noqa: E402
    CovidParams, ParametricDrift, StructuredDiffusion,
    NormalisedNet, ScaledDrift, ScaledDiffusion, DIM, K_NOISE,
    zero_final_linear,
)


# Frozen u_χ of the models with χ = 1: sigmoid(40) rounds to 1 in float32 and
# float64, so χ = 1/2 + sigmoid(u_χ)/2 = 1 exactly.
ALPHA_ONE_U = 40.0


def make_neural_drift(scale: torch.Tensor, hid: int = 64) -> nn.Module:
    """μ_θ: 3-layer time-invariant MLP on the state divided by ``scale``, with a
    zero-initialised final layer, output multiplied by scale / 50."""
    base = TimeInvNet(DIM, hid, DIM)
    zero_final_linear(base)
    base = NormalisedNet(base, scale)
    return ScaledDrift(base, scale / 50.0)


def make_neural_diffusion(scale: torch.Tensor, hid: int = 64) -> nn.Module:
    """σ_φ: 3-layer time-invariant MLP on the state divided by ``scale``, with a
    zero-initialised final layer; diagonal noise of shape (B, K=5), one driver
    per compartment, bounded by 0.5 · scale / 10 through a tanh."""
    base = TimeInvNet(DIM, hid, K_NOISE)
    zero_final_linear(base)
    base = NormalisedNet(base, scale)
    return ScaledDiffusion(base, scale / 10.0)


def make_parametric_drift(init_params: CovidParams, perturb: float,
                          seed: int) -> nn.Module:
    return ParametricDrift(init=init_params, perturb=perturb, seed=seed)


def make_structured_diffusion(Lambda_init: float,
                              state_ref: torch.Tensor | None = None,
                              zero_additive: bool = False,
                              max_magnitude: float | None = None) -> nn.Module:
    """Bonyah's Eq. (9) diffusion with learnable Λ (see
    ``model.StructuredDiffusion``). With ``state_ref`` the diffusion acts on
    X / state_ref, so that at the per-million scale of the real data, with
    state_ref = (1e6, 1e3, 1e3, 1e2, 1e2), the same Λ magnitude gives noise
    proportional to state_ref rather than to its square."""
    return StructuredDiffusion(init=Lambda_init, state_ref=state_ref,
                               zero_additive=zero_additive,
                               max_magnitude=max_magnitude)


def make_model(config: str, scale: torch.Tensor, *,
               init_params: CovidParams, perturb: float, seed: int,
               Lambda_init: float, hid: int = 64,
               ) -> tuple[nn.Module, nn.Module, bool]:
    """(mu_net, sig_net, alpha_learnable) of one synthetic-study configuration.

    ``scale`` is the per-compartment scale of the neural drift and diffusion;
    ``init_params``, ``perturb`` and ``seed`` set the starting rate scalars of
    the parametric drift; ``Lambda_init`` the starting noise intensities of
    the structured diffusion.
    """
    if config == "parametric_fsde":
        return (make_parametric_drift(init_params, perturb, seed),
                make_structured_diffusion(Lambda_init), True)
    if config == "hybrid":
        return (make_parametric_drift(init_params, perturb, seed),
                make_neural_diffusion(scale, hid), True)
    if config == "full_neural":
        return (make_neural_drift(scale, hid),
                make_neural_diffusion(scale, hid), True)
    if config == "neural_sde":
        return (make_neural_drift(scale, hid),
                make_neural_diffusion(scale, hid), False)
    raise ValueError(f"unknown config: {config}")


CONFIGS = ("parametric_fsde", "hybrid", "full_neural", "neural_sde")
