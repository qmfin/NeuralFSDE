"""
Variance models of Section 4.3. Every model exposes

    simulate(t_grid, h, B, *, generator=None, device=None) -> (X, V)

with t_grid the uniform grid t_n = n h (n = 0..N), X (B, N+1) the forward-moneyness martingale X_t = S_t / F_{0,t}
(X_0 = 1) and V (B, N+1) the instantaneous variance. log X takes Euler steps of dX/X = sqrt(V) dZ with
dZ = rho dW + sqrt(1 - rho^2) dW_perp, where W is the Brownian motion of the variance.

    rough Bergomi  log V_t = log xi_0(t) - eta^2 t^(2H) / 2 + eta tilde W^H_t with alpha = H + 1/2 and a
                   learnable 4-knot piecewise-constant log xi_0; the Volterra integral is summed directly
    rough Heston   Caputo FSDE on V with drift lambda (theta - V+) and diffusion lambda nu sqrt(V+), V+ = max(V, 0)
                   (full truncation); six scalars alpha, lambda, theta, nu, V_0, rho
    Neural FSDE    Caputo FSDE on L = log V with drift mu_theta(L) + lambda (log xi_0(t) - L) and diffusion
                   sigma_phi(L) = c tanh(.), alpha = 1/2 + sigmoid(u_alpha) / 2 learnable
    Neural SDE     the Neural FSDE with alpha = 1

The neural drift and diffusion are 3-layer time-invariant tanh MLPs of width 64 whose last layer starts at zero.
The diffusion bound c is 3 for the Neural FSDE and 12 for the Neural SDE (Appendix D.4). The anchor-free variants
of Appendix D.5 drop lambda (log xi_0(t) - L) from the drift. Rough Heston, the Neural SDE and the Neural FSDE are
solved by the Euler-Maruyama scheme of Section 3.2 and differentiated by the discrete adjoint of Section 3.3; rough
Bergomi is differentiated by automatic differentiation (Appendix D.2). PDV (pdv.py) has the same interface.

Model names (make_model): rb, rh, nsde, nfsde and pdv (Table 2); nsde_noanchor and nfsde_noanchor (Appendix D.5);
nfsde_a55, nfsde_a65, nfsde_a75, nfsde_a85 and nfsde_a95, the Neural FSDE with alpha frozen at 0.55 ... 0.95
(Appendix D.6); nfsde_s1, nfsde_s2, ..., repetitions of the Neural FSDE whose seeds differ because the seed is
hashed from the model name (Appendix D.6).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR.parent))
sys.path.insert(0, str(OPT_DIR))

from data import MATURITY_BIN_EDGES, maturity_bins  # noqa: E402
from nfsde import TimeInvNet, adjoint_solve, alpha_to_u, u_to_alpha  # noqa: E402

HIDDEN = 64
# Knot edges of the piecewise-constant log xi_0 in years: under 30 days, 30 to 90, 90 to 180, 180 and over.
XI0_EDGES = tuple(d / 365.0 for d in MATURITY_BIN_EDGES)
FIXED_ALPHAS = (55, 65, 75, 85, 95)
SIGMA_MAX_MAG = {"nfsde": 3.0, "nsde": 12.0}


def asset_step(log_X_n: torch.Tensor, V_n: torch.Tensor, h: float,
               Z_asset_n: torch.Tensor) -> torch.Tensor:
    """One Euler step of d log X = -V/2 dt + sqrt(V) dZ."""
    V_pos = torch.clamp(V_n, min=1e-12)
    return log_X_n - 0.5 * V_pos * h + torch.sqrt(V_pos * h) * Z_asset_n


def _asset_paths(V: torch.Tensor, rho: torch.Tensor, Z_vol: torch.Tensor, Z_perp: torch.Tensor,
                 h) -> torch.Tensor:
    B, N = Z_perp.shape
    Z_asset = rho * Z_vol + torch.sqrt(1.0 - rho * rho) * Z_perp
    log_X = torch.zeros(B, N + 1, device=V.device, dtype=V.dtype)
    for n in range(N):
        log_X[:, n + 1] = asset_step(log_X[:, n], V[:, n], h, Z_asset[:, n])
    return torch.exp(log_X)


def _xi0_piecewise_constant(t_grid: torch.Tensor, log_xi0_knots: torch.Tensor) -> torch.Tensor:
    """log xi_0 on the grid: knot 0 before 30 days, 1 from 30 to 90, 2 from 90 to 180, 3 from 180 days on."""
    out = torch.zeros_like(t_grid)
    e = XI0_EDGES
    out[t_grid < e[0]] = log_xi0_knots[0]
    out[(t_grid >= e[0]) & (t_grid < e[1])] = log_xi0_knots[1]
    out[(t_grid >= e[1]) & (t_grid < e[2])] = log_xi0_knots[2]
    out[t_grid >= e[2]] = log_xi0_knots[3]
    return out


def _volterra_integral(Z: torch.Tensor, alpha: torch.Tensor, h: float) -> torch.Tensor:
    """I_n = sum_{j<n} w[n-1-j] Z_j with w[i] = h^(alpha-1/2) (i+1)^(alpha-1) / Gamma(alpha), the diffusion
    convolution of the Euler-Maruyama scheme at unit diffusion. Z (B, N) -> (B, N+1) with I_0 = 0."""
    B, N = Z.shape
    i = torch.arange(N, dtype=Z.dtype, device=Z.device)
    w = (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / torch.exp(torch.lgamma(alpha))
    n_idx = torch.arange(N, device=Z.device).view(N, 1)
    j_idx = torch.arange(N, device=Z.device).view(1, N)
    diff = n_idx - j_idx
    Wmat = torch.where(diff >= 0, w[diff.clamp(min=0)], torch.zeros_like(w[0]))
    out = torch.zeros(B, N + 1, dtype=Z.dtype, device=Z.device)
    out[:, 1:] = Z @ Wmat.T
    return out


# =====================================================================
# Neural drift and diffusion
# =====================================================================
class ZeroInitNet(nn.Module):
    """3-layer time-invariant tanh MLP whose last layer starts at zero (the neural drift mu_theta)."""

    def __init__(self, in_dim: int, hid: int, out_dim: int):
        super().__init__()
        self.net = TimeInvNet(in_dim, hid, out_dim)
        nn.init.zeros_(self.net.net[-1].weight)
        nn.init.zeros_(self.net.net[-1].bias)

    def forward(self, t, x):
        return self.net(t, x)


class TanhBoundedNet(nn.Module):
    """3-layer time-invariant tanh MLP bounded as max_mag * tanh(.), last layer starting at zero (the neural
    diffusion sigma_phi = c tanh(.))."""

    def __init__(self, in_dim: int, hid: int, out_dim: int, max_mag: float):
        super().__init__()
        self.net = TimeInvNet(in_dim, hid, out_dim)
        self.max_mag = max_mag
        nn.init.zeros_(self.net.net[-1].weight)
        nn.init.zeros_(self.net.net[-1].bias)

    def forward(self, t, x):
        return self.max_mag * torch.tanh(self.net(t, x))


class _NfsdeDrift(nn.Module):
    """mu_theta(L) + lambda (log xi_0(t) - L) with a 4-knot piecewise-constant log xi_0 and lambda > 0. All
    parameters live on this module, so the adjoint differentiates them with the drift."""

    def __init__(self, mu_neural: nn.Module, *, log_xi0_init: float = -3.0, lam_init: float = 1.0):
        super().__init__()
        self.mu_neural = mu_neural
        self.log_xi0_knots = nn.Parameter(torch.full((4,), log_xi0_init, dtype=torch.float32))
        self.log_lambda = nn.Parameter(torch.tensor(math.log(lam_init), dtype=torch.float32))

    def _log_xi0_at(self, t: torch.Tensor) -> torch.Tensor:
        t_val = float(t.item()) if t.dim() == 0 else float(t.flatten()[0])
        e = XI0_EDGES
        if t_val < e[0]:
            return self.log_xi0_knots[0]
        if t_val < e[1]:
            return self.log_xi0_knots[1]
        if t_val < e[2]:
            return self.log_xi0_knots[2]
        return self.log_xi0_knots[3]

    def forward(self, t, L):
        return self.mu_neural(t, L) + torch.exp(self.log_lambda) * (self._log_xi0_at(t) - L)


# =====================================================================
# Neural FSDE and Neural SDE on L = log V
# =====================================================================
class NeuralFSDEVol(nn.Module):
    """Caputo FSDE on L = log V: drift mu_theta(L) + lambda (log xi_0(t) - L), diffusion sigma_phi(L) = c tanh(.).

    anchor=False gives the anchor-free variant with drift mu_theta(L) alone. Parameters: the two MLPs, u_alpha,
    the initial log-variance L0, rho = tanh(rho_unbounded) and, when anchored, log_xi0_knots and log_lambda.
    """

    def __init__(self, *, sigma_max_mag: float, anchor: bool = True):
        super().__init__()
        inner_mu = ZeroInitNet(1, HIDDEN, 1)
        self.mu = _NfsdeDrift(inner_mu) if anchor else inner_mu
        self.sigma = TanhBoundedNet(1, HIDDEN, 1, max_mag=sigma_max_mag)
        self.u_alpha = nn.Parameter(torch.tensor(alpha_to_u(0.7), dtype=torch.float32))
        self.L0 = nn.Parameter(torch.tensor(-3.0, dtype=torch.float32))
        self.rho_unbounded = nn.Parameter(torch.tensor(math.atanh(-0.7), dtype=torch.float32))

    @property
    def alpha(self) -> torch.Tensor:
        return u_to_alpha(self.u_alpha)

    @property
    def rho(self) -> torch.Tensor:
        return torch.tanh(self.rho_unbounded)

    def variance(self, t_grid: torch.Tensor, h, Z_vol: torch.Tensor) -> torch.Tensor:
        B, N, _ = Z_vol.shape
        x0 = self.L0.view(1, 1).expand(B, 1)
        L = adjoint_solve(self.mu, self.sigma, t_grid[:N], h, x0, Z_vol, self.u_alpha)
        return torch.exp(L[:, :, 0])

    def simulate(self, t_grid, h, B, *, generator=None, device=None, dtype=torch.float32):
        device = device or self.L0.device
        N = t_grid.numel() - 1
        Z_vol = torch.randn(B, N, 1, generator=generator, device=device, dtype=dtype)
        Z_perp = torch.randn(B, N, generator=generator, device=device, dtype=dtype)
        V = self.variance(t_grid, h, Z_vol)
        return _asset_paths(V, self.rho, Z_vol[:, :, 0], Z_perp, h), V


class NeuralSDEVol(NeuralFSDEVol):
    """The Neural FSDE with alpha = 1 (u_alpha frozen at 40, where the sigmoid equals 1 in single precision)."""

    def __init__(self, *, sigma_max_mag: float, anchor: bool = True):
        super().__init__(sigma_max_mag=sigma_max_mag, anchor=anchor)
        self.u_alpha = nn.Parameter(torch.tensor(40.0, dtype=torch.float32), requires_grad=False)


# =====================================================================
# Rough Bergomi
# =====================================================================
class RoughBergomi(nn.Module):
    """log V_t = log xi_0(t) - eta^2 t^(2H) / 2 + eta tilde W^H_t with H = alpha - 1/2 and
    tilde W^H_t = sqrt(2H) int_0^t (t-s)^(H-1/2) dW_s, i.e. a Caputo FSDE on log V with constant diffusion
    intensity eta sqrt(2H) Gamma(alpha). The Volterra integral is summed directly because the diffusion depends on
    alpha, which the adjoint's alpha-gradient does not allow for."""

    def __init__(self):
        super().__init__()
        self.u_alpha = nn.Parameter(torch.tensor(alpha_to_u(0.6), dtype=torch.float32))
        self.log_eta = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))
        self.rho_unbounded = nn.Parameter(torch.tensor(math.atanh(-0.7), dtype=torch.float32))
        self.log_xi0_knots = nn.Parameter(torch.full((4,), -3.2, dtype=torch.float32))

    @property
    def alpha(self):
        return u_to_alpha(self.u_alpha)

    @property
    def H(self):
        return self.alpha - 0.5

    @property
    def eta(self):
        return torch.exp(self.log_eta)

    @property
    def rho(self):
        return torch.tanh(self.rho_unbounded)

    def variance(self, t_grid: torch.Tensor, h, Z_vol: torch.Tensor) -> torch.Tensor:
        alpha, H, eta = self.alpha, self.H, self.eta
        bare = _volterra_integral(Z_vol[:, :, 0], alpha, h)
        eta_tilde_W = (eta * torch.sqrt(2.0 * H) * torch.exp(torch.lgamma(alpha))) * bare
        compensator = -0.5 * eta * eta * (t_grid ** (2.0 * H))
        log_xi0 = _xi0_piecewise_constant(t_grid, self.log_xi0_knots)
        return torch.exp(log_xi0.unsqueeze(0) + compensator.unsqueeze(0) + eta_tilde_W)

    def simulate(self, t_grid, h, B, *, generator=None, device=None, dtype=torch.float32):
        device = device or self.log_eta.device
        N = t_grid.numel() - 1
        Z_vol = torch.randn(B, N, 1, generator=generator, device=device, dtype=dtype)
        Z_perp = torch.randn(B, N, generator=generator, device=device, dtype=dtype)
        V = self.variance(t_grid, h, Z_vol)
        return _asset_paths(V, self.rho, Z_vol[:, :, 0], Z_perp, h), V


# =====================================================================
# Rough Heston
# =====================================================================
class _RoughHestonTerm(nn.Module):
    """Drift or diffusion of rough Heston for the adjoint solver. The scalars are parameters of the RoughHeston
    module; parameters() lists the ones this term depends on, so the adjoint returns their gradients (lambda,
    shared by both terms, receives the sum of the two contributions)."""

    def __init__(self, owner: nn.Module, kind: str):
        super().__init__()
        object.__setattr__(self, "_owner", owner)
        self.kind = kind

    def parameters(self, recurse: bool = True):
        o = self._owner
        return iter((o.log_lambda, o.log_theta) if self.kind == "drift" else (o.log_lambda, o.log_nu))

    def forward(self, t, V):
        o = self._owner
        V_pos = torch.clamp(V, min=0.0)
        if self.kind == "drift":
            return torch.exp(o.log_lambda) * (torch.exp(o.log_theta) - V_pos)
        return torch.exp(o.log_lambda) * torch.exp(o.log_nu) * torch.sqrt(V_pos)


class RoughHeston(nn.Module):
    """V_t = V_0 + (1/Gamma(alpha)) int_0^t (t-s)^(alpha-1) [lambda (theta - V_s+) ds + lambda nu sqrt(V_s+) dW_s],
    V+ = max(V, 0) (full truncation). Six scalars: alpha, lambda, theta, nu, V_0 and rho."""

    def __init__(self):
        super().__init__()
        self.u_alpha = nn.Parameter(torch.tensor(alpha_to_u(0.7), dtype=torch.float32))
        self.log_lambda = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))
        self.log_theta = nn.Parameter(torch.tensor(math.log(0.04), dtype=torch.float32))
        self.log_nu = nn.Parameter(torch.tensor(math.log(0.5), dtype=torch.float32))
        self.log_V0 = nn.Parameter(torch.tensor(math.log(0.04), dtype=torch.float32))
        self.rho_unbounded = nn.Parameter(torch.tensor(math.atanh(-0.7), dtype=torch.float32))
        self.mu_net = _RoughHestonTerm(self, "drift")
        self.sigma_net = _RoughHestonTerm(self, "diffusion")

    @property
    def alpha(self):
        return u_to_alpha(self.u_alpha)

    @property
    def rho(self):
        return torch.tanh(self.rho_unbounded)

    def variance(self, t_grid: torch.Tensor, h, Z_vol: torch.Tensor) -> torch.Tensor:
        B, N, _ = Z_vol.shape
        x0 = torch.exp(self.log_V0).view(1, 1).expand(B, 1)
        V = adjoint_solve(self.mu_net, self.sigma_net, t_grid[:N], h, x0, Z_vol, self.u_alpha)
        return torch.clamp(V[:, :, 0], min=0.0)

    def simulate(self, t_grid, h, B, *, generator=None, device=None, dtype=torch.float32):
        device = device or self.log_V0.device
        N = t_grid.numel() - 1
        Z_vol = torch.randn(B, N, 1, generator=generator, device=device, dtype=dtype)
        Z_perp = torch.randn(B, N, generator=generator, device=device, dtype=dtype)
        V = self.variance(t_grid, h, Z_vol)
        return _asset_paths(V, self.rho, Z_vol[:, :, 0], Z_perp, h), V


# =====================================================================
# Names
# =====================================================================
def is_neural(name: str) -> bool:
    """True for the Neural FSDE and Neural SDE models, which have a diffusion bound."""
    return name.startswith(("nfsde", "nsde"))


def diffusion_bound(name: str, override: float | None = None) -> float | None:
    """Diffusion bound c of a model: the override if given, else 3 for the Neural FSDE models and 12 for the
    Neural SDE models (Appendix D.4); None for models without a neural diffusion."""
    if not is_neural(name):
        return None
    if override is not None:
        return float(override)
    return SIGMA_MAX_MAG["nsde" if name.startswith("nsde") else "nfsde"]


def make_model(name: str, *, sigma_max_mag: float | None = None, r_hist=None) -> nn.Module:
    """Model by name (see the module docstring). sigma_max_mag overrides the default diffusion bound of a neural
    model; r_hist (trailing daily log-returns, most recent first) is required for pdv."""
    if name == "rb":
        return RoughBergomi()
    if name == "rh":
        return RoughHeston()
    if name == "pdv":
        from pdv import PDVModel
        if r_hist is None:
            raise ValueError("pdv needs the trailing returns r_hist")
        return PDVModel(r_hist)
    c = diffusion_bound(name, sigma_max_mag)
    if name == "nsde":
        return NeuralSDEVol(sigma_max_mag=c)
    if name == "nsde_noanchor":
        return NeuralSDEVol(sigma_max_mag=c, anchor=False)
    if name == "nfsde" or re.fullmatch(r"nfsde_s[1-9]\d*", name):
        return NeuralFSDEVol(sigma_max_mag=c)
    if name == "nfsde_noanchor":
        return NeuralFSDEVol(sigma_max_mag=c, anchor=False)
    m = re.fullmatch(r"nfsde_a(\d+)", name)
    if m and int(m.group(1)) in FIXED_ALPHAS:
        model = NeuralFSDEVol(sigma_max_mag=c)
        model.u_alpha = nn.Parameter(
            torch.tensor(alpha_to_u(int(m.group(1)) / 100.0), dtype=torch.float32), requires_grad=False)
        return model
    raise ValueError(f"unknown model name: {name}")


def init_from_day(model: nn.Module, day_df) -> None:
    """Set the level parameters from the day's near-money (|k| <= 0.05) implied volatilities: the initial variance
    (L0 = log V_0, or log_V0 for rough Heston) from the median implied volatility of the 50 shortest-maturity
    near-money quotes, and the four log xi_0 knots (rough Bergomi and the anchored neural models) from the median
    near-money implied volatility in each maturity bin (all near-money quotes when a bin has none). Each value is
    the log of the squared volatility, floored at log(1e-4)."""
    iv = day_df["implied_vol"].to_numpy(np.float64)
    days = day_df["days"].to_numpy(np.int64)
    near = np.abs(day_df["k"].to_numpy(np.float64)) <= 0.05
    if not near.any():
        return
    shortest = np.argsort(days[near], kind="stable")[:50]
    L0 = float(np.log(max(float(np.median(iv[near][shortest])) ** 2, 1e-4)))
    bins = maturity_bins(days)
    knots = []
    for b in range(4):
        m = near & (bins == b)
        v = float(np.median(iv[m] if m.any() else iv[near])) ** 2
        knots.append(np.log(max(v, 1e-4)))
    with torch.no_grad():
        if hasattr(model, "L0"):
            model.L0.fill_(L0)
        if hasattr(model, "log_V0"):
            model.log_V0.fill_(L0)
        for holder in (model, getattr(model, "mu", None)):
            if holder is not None and hasattr(holder, "log_xi0_knots"):
                holder.log_xi0_knots.copy_(torch.tensor(knots, dtype=holder.log_xi0_knots.dtype,
                                                        device=holder.log_xi0_knots.device))
