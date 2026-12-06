"""
European pricing on simulated forward-moneyness paths, the calibration loss of Section 4.3 and the implied
volatility error.

Quote i (maturity tau_i, strike K_i, forward F_i, rate r_i, call or put) is read at the grid point
n_i = round(tau_i / h), at least 1, and priced as

    C_i = exp(-r_i tau_i) F_i mean_b max(eps_i (X_{b, n_i} - K_i / F_i), 0),   eps_i = +1 (call) or -1 (put).

The calibration loss is  sum_g (1/|g|) sum_{i in g} (log(C_i + 0.01) - log(C_i^market + 0.01))^2  over the groups
g of training quotes: the four quadrants, or the four maturity bins of the log xi_0 knots under schedule (d);
groups without training quotes contribute nothing. Model prices are converted to implied volatilities by Newton
inversion of the Black-Scholes formula; quotes whose price does not invert are left out of the error.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from bs import newton_iv  # noqa: E402
from data import QUADRANTS, maturity_bins  # noqa: E402

EPS = 0.01
CHUNK_ELEMS = 2 ** 26     # paths x quotes per payoff chunk when averaging many paths
SIM_CHUNK = 131072        # paths per simulation batch


@dataclass
class QuoteBatch:
    """One day's quotes as tensors on the target device."""

    tau: torch.Tensor           # (M,) maturity in years
    K: torch.Tensor             # (M,) strike
    F: torch.Tensor             # (M,) forward
    r: torch.Tensor             # (M,) risk-free rate
    is_call: torch.Tensor       # (M,) bool
    market_price: torch.Tensor  # (M,) market price
    grid_idx: torch.Tensor      # (M,) grid point of the maturity
    discount: torch.Tensor      # (M,) exp(-r tau)
    moneyness: torch.Tensor     # (M,) K / F
    eps: torch.Tensor           # (M,) +1 call, -1 put

    @classmethod
    def from_frame(cls, day_df, *, T_max: float, N: int, device, dtype=torch.float32):
        h = T_max / N
        tau = day_df["tau"].to_numpy(np.float64)
        K = day_df["strike"].to_numpy(np.float64)
        F = day_df["forward"].to_numpy(np.float64)
        r = day_df["rate"].to_numpy(np.float64)
        is_call = day_df["is_call"].to_numpy(np.int64) == 1

        def to_t(x):
            return torch.as_tensor(x, dtype=dtype, device=device)

        return cls(
            tau=to_t(tau), K=to_t(K), F=to_t(F), r=to_t(r),
            is_call=torch.as_tensor(is_call, dtype=torch.bool, device=device),
            market_price=to_t(day_df["price"].to_numpy(np.float64)),
            grid_idx=torch.as_tensor(np.clip(np.round(tau / h).astype(np.int64), 1, N), device=device),
            discount=to_t(np.exp(-r * tau)),
            moneyness=to_t(K / F),
            eps=to_t(np.where(is_call, 1.0, -1.0)),
        )


def _payoff_sum(X: torch.Tensor, batch: QuoteBatch) -> torch.Tensor:
    """Per-quote sum over paths of the forward-moneyness payoff, accumulated in float64 over path chunks."""
    B, M = X.shape[0], batch.grid_idx.numel()
    step = max(1, CHUNK_ELEMS // M)
    acc = torch.zeros(M, dtype=torch.float64, device=X.device)
    for s in range(0, B, step):
        xs = X[s:s + step][:, batch.grid_idx]
        acc += torch.relu(batch.eps.unsqueeze(0) * (xs - batch.moneyness.unsqueeze(0))).sum(0, dtype=torch.float64)
    return acc


def model_prices(X: torch.Tensor, batch: QuoteBatch) -> torch.Tensor:
    """Monte Carlo prices (M,) from forward-moneyness paths X (B, N+1); differentiable."""
    B, M = X.shape[0], batch.grid_idx.numel()
    if B * M <= CHUNK_ELEMS:
        payoff = torch.relu(batch.eps.unsqueeze(0) * (X[:, batch.grid_idx] - batch.moneyness.unsqueeze(0)))
        return batch.discount * batch.F * payoff.mean(dim=0)
    return batch.discount * batch.F * (_payoff_sum(X, batch) / B).to(X.dtype)


def mc_prices(model, t_grid, h, B: int, generator, device, batch: QuoteBatch) -> torch.Tensor:
    """Prices from B simulated paths; above SIM_CHUNK paths the simulation runs in batches that continue the same
    generator stream."""
    if B <= SIM_CHUNK:
        X, _ = model.simulate(t_grid, h, B, generator=generator, device=device)
        return model_prices(X, batch)
    acc = torch.zeros(batch.grid_idx.numel(), dtype=torch.float64, device=device)
    done = 0
    while done < B:
        b = min(SIM_CHUNK, B - done)
        X, _ = model.simulate(t_grid, h, b, generator=generator, device=device)
        acc += _payoff_sum(X, batch)
        done += b
        del X
    return batch.discount * batch.F * (acc / B).to(torch.float32)


def loss_groups(day_df, train_mask: np.ndarray, *, by_maturity: bool, device) -> list[torch.Tensor]:
    """Boolean masks of the non-empty groups of training quotes: the four quadrants, or with by_maturity the four
    maturity bins of the log xi_0 knots."""
    if by_maturity:
        labels = maturity_bins(day_df["days"].to_numpy(np.int64))
        names = range(4)
    else:
        labels = day_df["split_q"].to_numpy()
        names = QUADRANTS
    groups = []
    for name in names:
        m = (labels == name) & train_mask
        if m.any():
            groups.append(torch.as_tensor(m, dtype=torch.bool, device=device))
    return groups


def price_log_loss(model_p: torch.Tensor, market_p: torch.Tensor, groups: list[torch.Tensor]) -> torch.Tensor:
    """sum over groups of the mean of (log(C + EPS) - log(C_market + EPS))^2."""
    sq = (torch.log(model_p + EPS) - torch.log(market_p + EPS)) ** 2
    return torch.stack([sq[g].mean() for g in groups]).sum()


def implied_vols(model_p: torch.Tensor, batch: QuoteBatch) -> np.ndarray:
    """Black-Scholes implied volatilities of model prices (NaN where the inversion fails)."""
    return newton_iv(
        model_p.detach().cpu().numpy().astype(np.float64),
        batch.F.cpu().numpy().astype(np.float64),
        batch.K.cpu().numpy().astype(np.float64),
        batch.tau.cpu().numpy().astype(np.float64),
        batch.r.cpu().numpy().astype(np.float64),
        batch.is_call.cpu().numpy(),
        sigma_min=1e-3, sigma_max=5.0,
    )


def iv_rmse_bps(model_iv: np.ndarray, market_iv: np.ndarray, split_q: np.ndarray,
                test_mask: np.ndarray | None = None) -> dict[str, float]:
    """Root-mean-square implied-volatility error in basis points over all quotes ("all") and per quadrant,
    restricted to test_mask when given; quotes whose model price did not invert are left out."""
    out = {}
    for q in ("all",) + QUADRANTS:
        m = np.ones(len(split_q), dtype=bool) if q == "all" else (split_q == q)
        if test_mask is not None:
            m = m & test_mask
        m = m & np.isfinite(model_iv)
        out[q] = (float(np.sqrt(np.mean((model_iv[m] - market_iv[m]) ** 2)) * 1e4) if m.any()
                  else float("nan"))
    return out
