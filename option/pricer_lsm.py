"""
Least-squares Monte Carlo (LSM) for the American SPY options of Section 4.3 (Appendix D.2).

Each model simulates the forward-moneyness martingale X_t = S_t / F_{0,t} with its variance V_t on the grid
t_n = n h. The day's forward curve log F_{0,t} = log S_0 + (r - q) t, fitted by least squares to the quoted
forwards, gives the spot paths S_{t_n} = S_0 exp((r - q) t_n) X_{t_n}; cash flows are discounted at the day's mean
risk-free rate. Each option's maturity is rounded to the nearest grid point n_tau, and exercise is allowed at every
grid point from t_1 to t_{n_tau}.

Backward induction: every path's discounted cash flow starts at its payoff at maturity. Stepping back, the
continuation value is the ridge-regularised (ridge 1e-3) least-squares regression of the cash flows on all
monomials of total degree at most poly_deg in (S_{t_n}, V_{t_n}, V_{t_{n-1}}, ..., V_{t_{n-lag_K}}), each divided by
its mean over paths (21 functions for degree 2 and three lags); the regression uses all paths. A path exercises
when the option is in the money and its discounted payoff exceeds the regression estimate. The price is the mean
discounted cash flow over the same paths.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch

LAG_K = 3
POLY_DEG = 2
RIDGE = 1e-3
LSM_CHUNK_ABOVE = 8192      # with more paths than this, options are priced in chunks
LSM_CHUNK_ELEMS = 2 ** 25   # paths x options per chunk


def fit_forward_curve(day_df) -> tuple[float, float]:
    """(S_0, r - q) from the least-squares fit of log forward = log S_0 + (r - q) tau over the day's quotes."""
    F = day_df["forward"].to_numpy(np.float64)
    T = day_df["tau"].to_numpy(np.float64)
    A = np.column_stack([np.ones_like(T), T])
    (log_S0, r_minus_q), *_ = np.linalg.lstsq(A, np.log(F), rcond=None)
    return float(np.exp(log_S0)), float(r_minus_q)


def build_basis(S_n: torch.Tensor, V_lags: list[torch.Tensor], poly_deg: int = POLY_DEG) -> torch.Tensor:
    """All monomials of total degree at most poly_deg (2 or 3) in [S_n, V_n, V_{n-1}, ...], each feature divided
    by its mean over paths. Returns (B, n_basis)."""
    feats = [S_n / S_n.mean().clamp(min=1e-3)] + [v / v.mean().clamp(min=1e-6) for v in V_lags]
    F = torch.stack(feats, dim=1)
    nf = F.shape[1]
    pieces = [torch.ones(F.shape[0], 1, device=F.device, dtype=F.dtype), F]
    idx_i, idx_j = torch.tril_indices(nf, nf, device=F.device)
    pieces.append(F[:, idx_i] * F[:, idx_j])
    if poly_deg >= 3:
        triples = torch.tensor(list(itertools.combinations_with_replacement(range(nf), 3)), device=F.device)
        pieces.append(F[:, triples[:, 0]] * F[:, triples[:, 1]] * F[:, triples[:, 2]])
    return torch.cat(pieces, dim=1)


def _backward_induction(X, V, F_grid, t_grid, Ks, taus, is_calls, r: float, *, lag_K: int, poly_deg: int):
    """Discounted cash flows (B, M) and exercise grid indices (B, M) of the LSM policy."""
    B, N1 = X.shape
    N = N1 - 1
    dtype, device = X.dtype, X.device
    h = (t_grid[1] - t_grid[0]).item()
    n_T = torch.clamp(torch.round(taus / h).long(), min=1, max=N)
    S = F_grid.unsqueeze(0) * X
    eps = torch.where(is_calls, torch.ones(1, device=device, dtype=dtype), -torch.ones(1, device=device, dtype=dtype))
    disc_to_t0 = torch.exp(-r * t_grid)
    payoff_T = torch.relu(eps.unsqueeze(0) * (S[:, n_T] - Ks.unsqueeze(0)))
    disc_cf = disc_to_t0[n_T].unsqueeze(0) * payoff_T
    tau_idx = n_T.unsqueeze(0).expand(B, -1).clone()
    for n in range(N - 1, 0, -1):
        active = n_T >= n
        if not active.any():
            continue
        S_n = S[:, n]
        feats = build_basis(S_n, [V[:, max(n - k, 0)] for k in range(lag_K + 1)], poly_deg=poly_deg)
        n_basis = feats.shape[1]
        a_idx = active.nonzero(as_tuple=True)[0]
        rhs = feats.T @ disc_cf[:, a_idx]
        for ridge in (RIDGE, RIDGE * 100, RIDGE * 10000):
            try:
                beta = torch.linalg.solve(feats.T @ feats + ridge * torch.eye(n_basis, device=device, dtype=dtype),
                                          rhs)
                break
            except torch.linalg.LinAlgError:
                continue
        else:
            beta = torch.linalg.lstsq(feats, disc_cf[:, a_idx]).solution
        cont = feats @ beta
        immediate = torch.relu(eps[a_idx].unsqueeze(0) * (S_n.unsqueeze(1) - Ks[a_idx].unsqueeze(0)))
        immediate_t0 = disc_to_t0[n] * immediate
        exercise = (immediate > 0) & (immediate_t0 > cont)
        disc_cf[:, a_idx] = torch.where(exercise, immediate_t0, disc_cf[:, a_idx])
        tau_idx[:, a_idx] = torch.where(exercise, torch.full_like(tau_idx[:, a_idx], n), tau_idx[:, a_idx])
    return disc_cf, tau_idx


@torch.no_grad()
def lsm_exercise_policy(X, V, F_grid, t_grid, Ks, taus, is_calls, r: float, *,
                        lag_K: int = LAG_K, poly_deg: int = POLY_DEG) -> torch.Tensor:
    """Exercise grid index (B, M) of every path and option under the LSM policy."""
    return _backward_induction(X, V, F_grid, t_grid, Ks, taus, is_calls, r, lag_K=lag_K, poly_deg=poly_deg)[1]


@torch.no_grad()
def lsm_price(X, V, F_grid, t_grid, Ks, taus, is_calls, r: float, *,
              lag_K: int = LAG_K, poly_deg: int = POLY_DEG) -> torch.Tensor:
    """LSM prices (M,), regression and valuation on the same paths. Above LSM_CHUNK_ABOVE paths the options are
    priced in chunks (each option's regression uses only its own cash flows, so chunking changes only rounding)."""
    B, M = X.shape[0], Ks.numel()
    step = M if B <= LSM_CHUNK_ABOVE else max(1, LSM_CHUNK_ELEMS // B)
    return torch.cat([
        _backward_induction(X, V, F_grid, t_grid, Ks[s:s + step], taus[s:s + step], is_calls[s:s + step], r,
                            lag_K=lag_K, poly_deg=poly_deg)[0].mean(dim=0)
        for s in range(0, M, step)])


def lsm_replay(X, F_grid, t_grid, Ks, is_calls, r: float, tau_idx: torch.Tensor) -> torch.Tensor:
    """Mean discounted payoff (M,) at fixed exercise indices tau_idx (B, M); differentiable through X."""
    eps = torch.where(is_calls, torch.ones(1, device=X.device, dtype=X.dtype),
                      -torch.ones(1, device=X.device, dtype=X.dtype))
    S = F_grid.unsqueeze(0) * X
    payoff = torch.relu(eps.unsqueeze(0) * (torch.gather(S, 1, tau_idx) - Ks.unsqueeze(0)))
    return (torch.exp(-r * t_grid)[tau_idx] * payoff).mean(dim=0)
