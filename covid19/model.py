"""
Components of Bonyah's stochastic fractional COVID-19 model (Section 4.2).

Reference: Bonyah, Juga, Matsebula, Chukwu, "On the Modeling of COVID-19 Spread
via Fractional Derivative: A Stochastic Approach", Math. Models Comp. Sim. 15(2)
(2023), pp. 338-356.

The model is a Caputo fractional SDE on five compartments
    X = (S_c, E, I, A, T) ∈ ℝ⁵_+
where S_c is susceptible, E exposed, I symptomatic-infectious, A asymptomatic-
infectious and T treatment (the recovered class R enters none of the other
equations and is left out). The drift is their system (7),
    Ṡ_c = Π − λ S_c − μ S_c
    Ė   = λ S_c − Q1 E
    İ   = σρ E − Q2 I
    Ȧ   = σ(1−ρ) E − μ A
    Ṫ   = ν1 I − Q3 T
with the force of infection
    λ = β (I + θ1 T + θ2 A)
and Q1 = μ + σ, Q2 = μ + ν1 + ν2, Q3 = α_T + μ. The 10 distinct rate scalars
are {Π, β, μ, θ1, θ2, σ, α_T, ν1, ν2, ρ}. Bonyah's treatment-recovery rate α
is called ``alpha_T`` here; the fractional order is χ in the paper and
``alpha`` in the solver.

The diffusion is their Eq. (9): independent Brownian drivers β_j(t),
j = 1..5, one per compartment, with quadratic-in-state diagonal noise
    dS_c +=  (Λ_11 S_c + Λ_12) S_c dβ_1
    dE   +=  (Λ_21 E   + Λ_22) E   dβ_2
    dI   +=  (Λ_31 I   + Λ_32) I   dβ_3
    dA   +=  (Λ_41 A   + Λ_42) A   dβ_4
    dT   +=  (Λ_51 T   + Λ_52) T   dβ_5
giving 10 noise intensities Λ (5 × 2). The diffusion output has shape (B, 5)
and multiplies the noise Z of shape (B, N, 5) element-wise, so the Z tensor
passed to ``adjoint_solve`` has K = 5 columns, one per compartment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


# Compartment indices for the Bonyah convention X = (S_c, E, I, A, T).
SC_IDX, E_IDX, I_IDX, A_IDX, T_IDX = 0, 1, 2, 3, 4
DIM = 5
K_NOISE = 5  # one independent Brownian driver per compartment

# Parameter names in canonical order. Note alpha_T (Bonyah's α, treatment-
# recovery rate) is named to avoid a clash with the fractional order χ.
PARAM_NAMES = (
    "Pi", "beta", "mu", "theta1", "theta2",
    "sigma", "alpha_T", "nu1", "nu2", "rho",
)


@dataclass
class CovidParams:
    """Container for the 10 Bonyah rate parameters of system (7)."""
    Pi: float
    beta: float
    mu: float
    theta1: float
    theta2: float
    sigma: float
    alpha_T: float
    nu1: float
    nu2: float
    rho: float

    @classmethod
    def bonyah_table2(cls) -> "CovidParams":
        """The values of Bonyah et al.'s Table 2, which give a single θ = 0.8
        for both infectiousness modifiers θ1 and θ2."""
        return cls(
            Pi=0.6, beta=0.6, mu=0.1,
            theta1=0.8, theta2=0.8,
            sigma=0.6, alpha_T=0.4,
            nu1=0.04, nu2=0.005,
            rho=0.6,
        )

    def as_tensor(self, device=None, dtype=torch.float32) -> torch.Tensor:
        return torch.tensor(
            [getattr(self, n) for n in PARAM_NAMES], device=device, dtype=dtype
        )


def covid_drift(X: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Bonyah system (7) drift. ``p`` carries the 10 positive rate scalars in
    PARAM_NAMES order.

    Parameters
    ----------
    X : (B, 5) tensor with columns (S_c, E, I, A, T).
    p : (10,) tensor of rate scalars.
    """
    Sc, E, I_, A, Tt = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
    Pi, beta, mu, th1, th2, sig, alpha_T, nu1, nu2, rho = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9],
    )
    lam = beta * (I_ + th1 * Tt + th2 * A)
    Q1 = mu + sig
    Q2 = mu + nu1 + nu2
    Q3 = alpha_T + mu

    f = torch.empty_like(X)
    f[:, SC_IDX] = Pi - lam * Sc - mu * Sc
    f[:, E_IDX]  = lam * Sc - Q1 * E
    f[:, I_IDX]  = sig * rho * E - Q2 * I_
    f[:, A_IDX]  = sig * (1.0 - rho) * E - mu * A
    f[:, T_IDX]  = nu1 * I_ - Q3 * Tt
    return f


def covid_truth_diffusion(X: torch.Tensor, Lambdas: torch.Tensor) -> torch.Tensor:
    """Bonyah Eq. (9) per-compartment diffusion.

    For compartment j ∈ {0..4} (S_c, E, I, A, T):
        σ_j(X) = (Λ_{j1} X_j + Λ_{j2}) X_j

    multiplied externally by Z[..., j] (independent Brownian increment per
    compartment). Returns shape (B, 5).

    Parameters
    ----------
    X : (B, 5) state.
    Lambdas : (5, 2) tensor of (Λ_{j1}, Λ_{j2}) pairs in row order
              (S_c, E, I, A, T).
    """
    out = (Lambdas[:, 0].unsqueeze(0) * X + Lambdas[:, 1].unsqueeze(0)) * X
    return out


# ----------------------------------------------------------------------- modules

class ParametricDrift(nn.Module):
    """Learnable drift in Bonyah's system-(7) parametric class.

    Each of the 10 rate parameters is parametrised as ``exp(raw)`` so it stays
    positive under unconstrained gradient updates. The starting values are
    ``init`` multiplied by exp(perturb·z), with z standard normal drawn from a
    generator seeded with ``seed`` (separate from the global random stream).

    forward(t, X) ignores t (autonomous) and returns shape (B, 5).
    """

    def __init__(self, init: CovidParams, perturb: float, seed: int):
        super().__init__()
        log_init = torch.tensor(
            [math.log(getattr(init, n)) for n in PARAM_NAMES], dtype=torch.float32
        )
        if perturb > 0:
            g = torch.Generator()
            g.manual_seed(seed)
            log_init = log_init + perturb * torch.randn(log_init.shape, generator=g)
        self.log_p = nn.Parameter(log_init)

    def params(self) -> torch.Tensor:
        return torch.exp(self.log_p)

    def forward(self, t, X):  # t ignored
        return covid_drift(X, self.params())

    def named_param_dict(self) -> dict[str, float]:
        p = self.params().detach().cpu().tolist()
        return dict(zip(PARAM_NAMES, p))


class TruthDrift(nn.Module):
    """Drift module that holds CovidParams as constants (for the truth)."""

    def __init__(self, params: CovidParams):
        super().__init__()
        self.register_buffer("p", params.as_tensor())

    def forward(self, t, X):
        return covid_drift(X, self.p)


class StructuredDiffusion(nn.Module):
    """Bonyah Eq. (9) structured diffusion with 10 learnable Λ scalars.

    Stores Λ as a (5, 2) tensor whose row j is (Λ_{j1}, Λ_{j2}). The entries
    are stored as they are, not through exp, because they may be small or
    zero.

    The diffusion acts on the normalised state $\\tilde X = X / X_{\\text{ref}}$
    and is multiplied by $X_{\\text{ref}}$ on output,
    $\\sigma_j(X) = X_{\\text{ref},j} \\big(\\Lambda_{j,1}\\tilde X_j + \\Lambda_{j,2}\\big)\\tilde X_j$,
    so the same Λ magnitudes suit Bonyah's absolute-population scale
    (X_j ~ 10) and the per-million scale of the real data (X_j up to 10^6).
    With ``state_ref=None`` it is Bonyah's Eq. (9) on the raw state.

    Initialisation: every Λ starts at ``init``; with ``zero_additive=True``
    the second column Λ_{j,2} starts at zero, leaving only the multiplicative
    term Λ_{j,1} X_j² / X_ref,j, which avoids an additive noise floor when a
    compartment approaches zero.

    ``max_magnitude`` (``None`` for no bound) caps $|\\sigma_j(X)|$ at
    max_magnitude · X_ref,j through a tanh, so that a single update of Λ
    cannot make the integrator diverge within one step.

    forward(t, X) returns σ(X) of shape (B, 5).
    """

    def __init__(self, init: float,
                 state_ref: torch.Tensor | None = None,
                 zero_additive: bool = False,
                 max_magnitude: float | None = None):
        super().__init__()
        init_t = init * torch.ones(5, 2)
        if zero_additive:
            init_t[:, 1] = 0.0
        self.Lambdas = nn.Parameter(init_t.float())
        if state_ref is None:
            self.register_buffer("state_ref", torch.ones(5, dtype=torch.float32))
        else:
            self.register_buffer("state_ref", state_ref.clone().float())
        self.max_magnitude = max_magnitude

    def forward(self, t, X):
        Xn = X / self.state_ref.unsqueeze(0)
        raw = (self.Lambdas[:, 0].unsqueeze(0) * Xn
               + self.Lambdas[:, 1].unsqueeze(0)) * Xn
        if self.max_magnitude is not None:
            raw = torch.tanh(raw / self.max_magnitude) * self.max_magnitude
        return raw * self.state_ref.unsqueeze(0)

    def named_param_dict(self) -> dict[str, float]:
        L = self.Lambdas.detach().cpu().tolist()
        out = {}
        names = ["Sc", "E", "I", "A", "T"]
        for j, nm in enumerate(names):
            out[f"Lambda_{nm}_1"] = L[j][0]
            out[f"Lambda_{nm}_2"] = L[j][1]
        return out


class TruthDiffusion(nn.Module):
    """Frozen Bonyah Eq. (9) diffusion for the synthetic truth, with all 10 Λ
    equal to ``Lambda_scalar`` and stored as buffers (not parameters)."""

    def __init__(self, Lambda_scalar: float):
        super().__init__()
        L = Lambda_scalar * torch.ones(5, 2, dtype=torch.float32)
        self.register_buffer("Lambdas", L)

    def forward(self, t, X):
        return covid_truth_diffusion(X, self.Lambdas)


# ----------------------------------------------------------- neural-net wrappers

class ScaledDiffusion(nn.Module):
    """Neural diffusion σ_φ(X) = max_magnitude · tanh(net(X)) · scale.

    Bonyah's compartments differ in magnitude by more than an order (S_c can
    exceed 5 while T can be near 0.5), so the network output is multiplied by
    a fixed per-compartment ``scale`` (derived from the standard deviation of
    the truth paths) and learns a normalised diffusion of order 1. The tanh
    bounds each component by ``max_magnitude * scale[i]``.
    """

    def __init__(self, base: nn.Module, scale: torch.Tensor,
                 max_magnitude: float = 0.5):
        super().__init__()
        self.base = base
        self.register_buffer("scale", scale.clone())
        self.max_magnitude = max_magnitude

    def forward(self, t, X):
        return torch.tanh(self.base(t, X)) * self.max_magnitude * self.scale


class ScaledDrift(nn.Module):
    """Neural drift μ_θ(X) = net(X) · scale, with a fixed per-compartment
    ``scale`` as in ``ScaledDiffusion``."""

    def __init__(self, base: nn.Module, scale: torch.Tensor):
        super().__init__()
        self.base = base
        self.register_buffer("scale", scale.clone())

    def forward(self, t, X):
        return self.base(t, X) * self.scale


def zero_final_linear(net: nn.Module) -> nn.Module:
    """Zero-initialise the last nn.Linear in ``net`` (in-place)."""
    last_linear = None
    for m in net.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is not None:
        nn.init.zeros_(last_linear.weight)
        if last_linear.bias is not None:
            nn.init.zeros_(last_linear.bias)
    return net


class NormalisedNet(nn.Module):
    """A wrapper that normalises X by ``scale`` before feeding to ``base``.

    Used so that an MLP trained on COVID compartments sees inputs of order 1.
    """

    def __init__(self, base: nn.Module, scale: torch.Tensor):
        super().__init__()
        self.base = base
        self.register_buffer("scale", scale.clone())

    def forward(self, t, X):
        return self.base(t, X / self.scale)
