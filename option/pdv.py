"""
Path-dependent volatility (PDV), the four-factor Markovian model of Guyon and Lekeufack (2023) in its
exponential-kernel form (Section 4.3, Appendix D.2):

    sigma_t = beta0 + beta1 R1_t + beta2 sqrt(R2_t)
    R1_t    = theta1 R1_fast,t + (1 - theta1) R1_slow,t      weighted average of past returns
    R2_t    = theta2 R2_fast,t + (1 - theta2) R2_slow,t      weighted average of past squared returns
    R1_j,t  = int lam1_j exp(-lam1_j (t - u)) dS_u / S_u
    R2_j,t  = int lam2_j exp(-lam2_j (t - u)) d<log S>_u

Nine scalars are calibrated: beta0, beta1, beta2, the mixing weights theta1 and theta2 (sigmoid) and the four decay
rates (exp, clamped to [0.5, 200] per year); sigma is clamped to [0.03, 1.5]. Under the pricing measure the model
simulates the forward-moneyness martingale d log X = -sigma^2 / 2 dt + sigma dW and feeds dW back into the R1
averages and sigma^2 dt into the R2 averages, with exact exponential decay per step. PDVModel has the simulate
interface of models.py (V = sigma^2), so the pricers and calibrators apply unchanged.

Initial state. At t = 0 each average is the exponentially weighted average of the trailing daily log-returns, most
recent first at ages k / 252 years, renormalised by 1 / (1 - exp(-lam K / 252)) for K returns. It depends on the
decay rates, so it is recomputed inside every gradient step. The trailing returns are, within the option sample,
the daily returns of the spot implied by each earlier trading day's forward curve, up to the return into the
previous trading day (European quotes: a 1/tau-weighted linear fit of log forward on tau over the day's
expirations, extrapolated to tau = 0; American quotes: the S_0 of pricer_lsm.fit_forward_curve), followed by the
daily returns of the S&P 500 index closes from the presample start (default 2021-01-04) to the first trading day
of the option sample.

The index closes are read from option/data/spx_history.csv, a CSV with the columns date (YYYY-MM-DD) and close
(S&P 500 index level), one row per trading day.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

SPX_HISTORY_CSV = OPT_DIR / "data" / "spx_history.csv"
PRESAMPLE_START = "2021-01-04"
TRADING_DT = 1.0 / 252.0         # age of one daily return (years)


# ---------------------------------------------------------------------------
# Trailing daily returns
# ---------------------------------------------------------------------------
def forward_implied_spot(df: pd.DataFrame) -> pd.Series:
    """Spot implied by each day's forward curve: the 1/tau-weighted linear fit of log forward on tau over the
    day's expirations, extrapolated to tau = 0. Indexed by trading day."""
    out = {}
    for d, day_df in df.groupby("date"):
        ft = day_df.groupby("expiration")[["tau", "forward"]].first()
        x = ft["tau"].to_numpy(np.float64)
        y = np.log(ft["forward"].to_numpy(np.float64))
        w = 1.0 / np.maximum(x, 1e-3)
        A = np.vstack([np.ones_like(x), x]).T
        Aw = A * w[:, None]
        beta = np.linalg.solve(A.T @ Aw, Aw.T @ y)
        out[d] = float(np.exp(beta[0]))
    return pd.Series(out).sort_index()


def spot_series(df: pd.DataFrame, *, american: bool) -> pd.Series:
    """In-sample daily spot: the forward-implied spot for European quotes, the S_0 of the American pricer
    (pricer_lsm.fit_forward_curve) for American quotes."""
    if not american:
        return forward_implied_spot(df)
    from pricer_lsm import fit_forward_curve
    return pd.Series({d: fit_forward_curve(g)[0] for d, g in df.groupby("date")}).sort_index()


def returns_before(spot: pd.Series, day: str) -> np.ndarray:
    """Daily log-returns of spot strictly before day, most recent first."""
    s = spot[spot.index < day]
    return np.diff(np.log(s.to_numpy(np.float64)))[::-1].copy()


def presample_returns(path: Path, start: str, first_day: str) -> np.ndarray:
    """Daily log-returns of the index closes from start to first_day (both included), most recent first."""
    closes = pd.read_csv(path, dtype={"date": str})
    if not {"date", "close"} <= set(closes.columns):
        raise ValueError(f"{path} needs the columns date and close")
    closes = closes[(closes["date"] >= start) & (closes["date"] <= first_day)].sort_values("date")
    if len(closes) < 2:
        raise ValueError(f"{path} has fewer than two closes between {start} and {first_day}")
    return np.diff(np.log(closes["close"].to_numpy(np.float64)))[::-1].copy()


def build_histories(df: pd.DataFrame, days, *, american: bool, path: Path = SPX_HISTORY_CSV,
                    presample_start: str = PRESAMPLE_START) -> dict[str, np.ndarray]:
    """{day: trailing daily log-returns, most recent first} for each day in days: the in-sample returns before
    the day, then the index returns before the sample. df is the full cleaned data (data.get_clean)."""
    spot = spot_series(df, american=american)
    presample = presample_returns(path, presample_start, spot.index[0])
    return {d: np.concatenate([returns_before(spot, d), presample]) for d in days}


# ---------------------------------------------------------------------------
# PDV model
# ---------------------------------------------------------------------------
class PDVModel(nn.Module):
    """Guyon-Lekeufack four-factor Markovian PDV, differentiable in its nine scalars. r_hist holds the trailing
    daily log-returns, most recent first (a buffer, not calibrated); V is sigma^2."""

    LAM_MIN, LAM_MAX = 0.5, 200.0   # decay rates, per year
    SIG_MIN, SIG_MAX = 0.03, 1.5    # the implied-volatility range of the data filter

    def __init__(self, r_hist: np.ndarray, *,
                 beta0=0.06, beta1=-0.08, beta2=0.60,
                 theta1=0.60, theta2=0.50,
                 lam1_fast=55.0, lam1_slow=10.0,
                 lam2_fast=20.0, lam2_slow=3.0):
        super().__init__()
        self.beta0 = nn.Parameter(torch.tensor(beta0))
        self.beta1 = nn.Parameter(torch.tensor(beta1))
        self.beta2 = nn.Parameter(torch.tensor(beta2))
        self.u_theta1 = nn.Parameter(torch.tensor(math.log(theta1 / (1 - theta1))))
        self.u_theta2 = nn.Parameter(torch.tensor(math.log(theta2 / (1 - theta2))))
        self.log_lam1 = nn.Parameter(torch.log(torch.tensor([lam1_fast, lam1_slow])))
        self.log_lam2 = nn.Parameter(torch.log(torch.tensor([lam2_fast, lam2_slow])))
        self.register_buffer("r_hist", torch.as_tensor(r_hist, dtype=torch.float32))

    @property
    def lam1(self):
        return torch.exp(self.log_lam1).clamp(self.LAM_MIN, self.LAM_MAX)

    @property
    def lam2(self):
        return torch.exp(self.log_lam2).clamp(self.LAM_MIN, self.LAM_MAX)

    @property
    def theta1(self):
        return torch.sigmoid(self.u_theta1)

    @property
    def theta2(self):
        return torch.sigmoid(self.u_theta2)

    def init_state(self):
        """(R1, R2), each (2,) [fast, slow]: the renormalised exponentially weighted averages of the trailing
        returns and squared returns. R2 is a variance rate: under constant volatility it tends to sigma^2."""
        K = self.r_hist.numel()
        ages = torch.arange(K, dtype=torch.float32, device=self.r_hist.device) * TRADING_DT
        r = self.r_hist
        out = []
        for lam in (self.lam1, self.lam2):
            w = lam.unsqueeze(1) * torch.exp(-lam.unsqueeze(1) * ages.unsqueeze(0))
            out.append(w / (1.0 - torch.exp(-lam * K * TRADING_DT)).unsqueeze(1))
        w1, w2 = out
        return (w1 * r.unsqueeze(0)).sum(dim=1), (w2 * (r * r).unsqueeze(0)).sum(dim=1)

    def sigma_of(self, R1f, R1s, R2f, R2s):
        R1 = self.theta1 * R1f + (1.0 - self.theta1) * R1s
        R2 = self.theta2 * R2f + (1.0 - self.theta2) * R2s
        sig = self.beta0 + self.beta1 * R1 + self.beta2 * torch.sqrt(torch.clamp(R2, min=1e-12))
        return torch.clamp(sig, self.SIG_MIN, self.SIG_MAX)

    def simulate(self, t_grid, h, B, *, generator=None, device=None, dtype=torch.float32):
        device = device or self.beta0.device
        N = t_grid.numel() - 1
        h_f = float(h)
        Z = torch.randn(B, N, generator=generator, device=device, dtype=dtype)
        l1 = self.lam1.to(device)
        l2 = self.lam2.to(device)
        d1 = torch.exp(-l1 * h_f)          # decay per step
        d2 = torch.exp(-l2 * h_f)
        sqh = math.sqrt(h_f)
        R1_0, R2_0 = self.init_state()
        R1 = R1_0.to(device).unsqueeze(0).expand(B, 2).clone()
        R2 = R2_0.to(device).unsqueeze(0).expand(B, 2).clone()
        log_X = torch.zeros(B, N + 1, device=device, dtype=dtype)
        V = torch.zeros(B, N + 1, device=device, dtype=dtype)
        for n in range(N):
            sig = self.sigma_of(R1[:, 0], R1[:, 1], R2[:, 0], R2[:, 1])
            V[:, n] = sig * sig
            dW = sqh * Z[:, n]
            log_X[:, n + 1] = log_X[:, n] - 0.5 * sig * sig * h_f + sig * dW
            R1 = d1.unsqueeze(0) * (R1 + l1.unsqueeze(0) * (sig * dW).unsqueeze(1))
            R2 = d2.unsqueeze(0) * R2 + (1.0 - d2).unsqueeze(0) * (sig * sig).unsqueeze(1)
        sigN = self.sigma_of(R1[:, 0], R1[:, 1], R2[:, 0], R2[:, 1])
        V[:, N] = sigN * sigN
        return torch.exp(log_X), V
