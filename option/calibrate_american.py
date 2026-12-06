"""
Cold-start calibration of one model to one trading day's American (SPY) quotes by least-squares Monte Carlo
(Section 4.3, Appendix D.2), with the schedules, seeds and Adam loop of calibrate.py.

The exercise policy is held fixed during differentiation: each Adam step (i) simulates the step's 2,048 paths
without gradients, runs the LSM backward induction (pricer_lsm.py) and records every path's exercise date for every
option, then (ii) re-simulates the same paths with gradients and prices each option as the mean discounted payoff
at the recorded dates; the loss is back-propagated through the simulator. The final evaluation prices the quotes
on 32,768 new paths with a new regression and converts the prices to implied volatilities by Newton inversion of
the Bjerksund-Stensland 2002 approximation at the day's fitted spot S_0 and carry r - q.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from bs import newton_iv_bs2002  # noqa: E402
from calibrate import (  # noqa: E402
    EVAL_SEED_OFFSET,
    CalibConfig,
    optimise,
    result,
    schedule_masks,
    seed_from,
    time_grid,
)
from models import init_from_day, make_model  # noqa: E402
from pricer_european import iv_rmse_bps, loss_groups, price_log_loss  # noqa: E402
from pricer_lsm import fit_forward_curve, lsm_exercise_policy, lsm_price, lsm_replay  # noqa: E402


def _inputs(day_df: pd.DataFrame, cfg: CalibConfig, device) -> dict:
    """Quote tensors, the time grid and the day's forward curve S_0 exp((r - q) t) on it."""
    S0, rmq = fit_forward_curve(day_df)
    h, t_grid = time_grid(cfg, device)

    def to_t(col):
        return torch.as_tensor(day_df[col].to_numpy(np.float64), dtype=torch.float32, device=device)

    return dict(
        S0=S0, rmq=rmq, h=h, t_grid=t_grid, F_grid=S0 * torch.exp(rmq * t_grid),
        r=float(day_df["rate"].mean()), K=to_t("strike"), tau=to_t("tau"), price=to_t("price"),
        is_call=torch.as_tensor(day_df["is_call"].to_numpy(np.int64) == 1, dtype=torch.bool, device=device),
    )


def evaluate_american(model, day_df: pd.DataFrame, *, seed: int, cfg: CalibConfig, device,
                      B: int | None = None, test_mask: np.ndarray | None = None) -> dict:
    """IV-RMSE (bps) of the model's LSM prices of the day's quotes on B paths (default cfg.B_eval) drawn from the
    evaluation seed (seed + 9999), with the day's forward curve and mean risk-free rate; test_mask restricts the
    scored quotes."""
    q = _inputs(day_df, cfg, device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + EVAL_SEED_OFFSET)
    with torch.no_grad():
        X, V = model.simulate(q["t_grid"], q["h"], B or cfg.B_eval, generator=gen, device=device)
        prices = lsm_price(X, V, q["F_grid"], q["t_grid"], q["K"], q["tau"], q["is_call"], q["r"])
    iv = newton_iv_bs2002(prices.cpu().numpy().astype(np.float64), q["S0"],
                          day_df["strike"].to_numpy(np.float64), day_df["tau"].to_numpy(np.float64),
                          day_df["rate"].to_numpy(np.float64), q["rmq"], day_df["is_call"].to_numpy() == 1)
    return iv_rmse_bps(iv, day_df["implied_vol"].to_numpy(np.float64), day_df["split_q"].to_numpy(), test_mask)


def calibrate_american(day_df: pd.DataFrame, model_class: str, *, schedule: str, cfg: CalibConfig, device,
                       sigma_max_mag: float | None = None, r_hist=None) -> dict:
    """Cold-start calibration of model_class to one day's American quotes under one schedule."""
    day = str(day_df["date"].iloc[0])
    seed = seed_from(day, model_class, american=True)
    torch.manual_seed(seed)
    model = make_model(model_class, sigma_max_mag=sigma_max_mag, r_hist=r_hist).to(device)
    init_from_day(model, day_df)

    q = _inputs(day_df, cfg, device)
    train, test = schedule_masks(day_df, schedule)
    if not train.any() or (test is not None and not test.any()):
        raise RuntimeError(f"no training or no scored quotes on {day} under schedule ({schedule})")
    groups = loss_groups(day_df, train, by_maturity=(schedule == "d"), device=device)
    gen = torch.Generator(device=device)

    def loss_fn():
        gen.manual_seed(seed + 1)
        with torch.no_grad():
            X0, V0 = model.simulate(q["t_grid"], q["h"], cfg.B_train, generator=gen, device=device)
            tau_idx = lsm_exercise_policy(X0, V0, q["F_grid"], q["t_grid"], q["K"], q["tau"], q["is_call"],
                                          q["r"])
        gen.manual_seed(seed + 1)
        X, _ = model.simulate(q["t_grid"], q["h"], cfg.B_train, generator=gen, device=device)
        model_p = lsm_replay(X, q["F_grid"], q["t_grid"], q["K"], q["is_call"], q["r"], tau_idx)
        return price_log_loss(model_p, q["price"], groups)

    optimise(model, loss_fn, cfg)
    rmse = evaluate_american(model, day_df, seed=seed, cfg=cfg, device=device, test_mask=test)
    return result(model, model_class, day, seed, sigma_max_mag, rmse)
