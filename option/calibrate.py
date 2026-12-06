"""
Cold-start calibration of one model to one trading day's European (SPXW) quotes (Section 4.3, Appendix D.2), and
what the European and American calibrations share: the train and test quotes of each schedule, the seeds, the
Adam loop, the stored results and the sweep over trading days used by run_european.py and
run_american_calibrate.py.

Schedules (schedule (b) is in eval_oos.py):
    (a) every quote trains the model and is scored;
    (c) one expiry is held out in each maturity range tau <= 30 days, 30 < tau <= 180 days and tau > 180 days that
        has one; the draw depends on the trading day only, so every model is scored on the same quotes; the model
        is trained on the other expiries and scored on the held-out ones;
    (d) the 30% of quotes with the highest volume train the model (ties broken by expiration, strike and type) and
        the others are scored; the loss is balanced over the maturity bins of the log xi_0 knots instead of the
        quadrants.

Calibration: the model is built after seeding torch with a hash of the trading day and the model name, its level
parameters are set from the day's implied volatilities (models.init_from_day), and Adam takes 60 steps with
learning rate 2e-2 for u_alpha and 5e-3 for every other parameter, gradient-norm clip 1, each step on the same
2,048 paths (common random numbers: the generator restarts from the seed + 1 at every step) on the uniform grid of
N = 128 steps over one year. A step whose loss or gradient is not finite is skipped and the parameters return to
the best state so far, the state after the step taken from the lowest loss; the model ends in that state. The
final evaluation prices the quotes on 32,768 new paths (generator seed + 9999).

Each result is a dict pickled to results/<SYMBOL>/<schedule>/<name>__<day>.pkl with the fields model (the saved
name), model_class (the make_model name), date, seed, sigma_max_mag (the diffusion bound, None without a neural
diffusion), final_alpha (the learned fractional order; alpha = H + 1/2 for rough Bergomi; None for PDV),
iv_rmse_bps (all-quadrant and per-quadrant IV-RMSE in basis points over the scored quotes) and state_dict.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import multiprocessing as mp
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from data import day_frames, get_clean, result_path, trading_days  # noqa: E402
from models import diffusion_bound, init_from_day, make_model  # noqa: E402
from pricer_european import (  # noqa: E402
    QuoteBatch,
    implied_vols,
    iv_rmse_bps,
    loss_groups,
    mc_prices,
    model_prices,
    price_log_loss,
)

SCHEDULES = ("a", "c", "d")
HOLDOUT_RANGES = ((0, 30), (30, 180), (180, np.inf))   # (lo, hi] in days
TRAIN_SHARE_D = 0.30
EVAL_SEED_OFFSET = 9999


@dataclass
class CalibConfig:
    T_max: float = 1.0
    N: int = 128
    B_train: int = 2048
    B_eval: int = 32768
    n_steps: int = 60
    lr_net: float = 5e-3
    lr_alpha: float = 2e-2
    grad_clip: float = 1.0


# ---------------------------------------------------------------------------
# Seeds and schedules
# ---------------------------------------------------------------------------
def seed_from(day: str, model_class: str, *, american: bool = False) -> int:
    """Seed of a calibration: a hash of the trading day (YYYY-MM-DD) and the model name."""
    key = f"{day}::{model_class}" + ("::amer" if american else "")
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def holdout_seed(day: str) -> int:
    """Seed of the schedule-(c) holdout: a hash of the trading day alone."""
    return int(hashlib.sha256(f"{day}::exp_holdout".encode("utf-8")).hexdigest()[:8], 16)


def expiry_holdout(day_df: pd.DataFrame) -> np.ndarray:
    """Schedule (c): mask of the quotes of the held-out expiries, one per non-empty maturity range."""
    rng = np.random.default_rng(holdout_seed(str(day_df["date"].iloc[0])))
    days_of = day_df.groupby("expiration", sort=True)["days"].first()
    held = []
    for lo, hi in HOLDOUT_RANGES:
        expiries = days_of.index[(days_of > lo) & (days_of <= hi)].to_numpy()
        if len(expiries):
            held.append(rng.choice(expiries))
    return day_df["expiration"].isin(held).to_numpy()


def liquidity_train(day_df: pd.DataFrame) -> np.ndarray:
    """Schedule (d): mask of the 30% of quotes with the highest volume."""
    n = len(day_df)
    keys = pd.DataFrame({"neg_volume": -day_df["volume"].to_numpy(np.float64),
                         "expiration": day_df["expiration"].to_numpy(),
                         "strike": day_df["strike"].to_numpy(np.float64),
                         "is_call": day_df["is_call"].to_numpy()})
    order = keys.sort_values(["neg_volume", "expiration", "strike", "is_call"], kind="mergesort").index.to_numpy()
    train = np.zeros(n, dtype=bool)
    train[order[:max(1, int(round(n * TRAIN_SHARE_D)))]] = True
    return train


def schedule_masks(day_df: pd.DataFrame, schedule: str) -> tuple[np.ndarray, np.ndarray | None]:
    """(training mask, scoring mask or None for every quote) of one schedule."""
    if schedule == "a":
        return np.ones(len(day_df), dtype=bool), None
    if schedule == "c":
        test = expiry_holdout(day_df)
        return ~test, test
    if schedule == "d":
        train = liquidity_train(day_df)
        return train, ~train
    raise ValueError(f"unknown schedule: {schedule}")


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def time_grid(cfg: CalibConfig, device) -> tuple[torch.Tensor, torch.Tensor]:
    h = torch.tensor(cfg.T_max / cfg.N, dtype=torch.float32, device=device)
    return h, torch.linspace(0, cfg.T_max, cfg.N + 1, device=device)


def make_optimizer(model: torch.nn.Module, cfg: CalibConfig) -> torch.optim.Optimizer:
    """Adam with learning rate lr_alpha for u_alpha and lr_net for every other trainable parameter."""
    alpha_params, other = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (alpha_params if name == "u_alpha" else other).append(p)
    groups = [{"params": g, "lr": lr} for g, lr in ((other, cfg.lr_net), (alpha_params, cfg.lr_alpha)) if g]
    return torch.optim.Adam(groups)


def optimise(model: torch.nn.Module, loss_fn, cfg: CalibConfig) -> None:
    """cfg.n_steps Adam steps on loss_fn(); the model ends in the state after the step taken from the lowest loss.
    A step with a non-finite loss or gradient is skipped and the model returns to that state."""
    opt = make_optimizer(model, cfg)
    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(cfg.n_steps):
        loss = loss_fn()
        opt.zero_grad()
        if not torch.isfinite(loss):
            model.load_state_dict(best_state)
            continue
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            opt.zero_grad()
            model.load_state_dict(best_state)
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)


def result(model: torch.nn.Module, model_class: str, day: str, seed: int, sigma_max_mag, rmse: dict) -> dict:
    return {
        "model_class": model_class,
        "date": day,
        "seed": seed,
        "sigma_max_mag": diffusion_bound(model_class, sigma_max_mag),
        "final_alpha": float(model.alpha.detach().cpu()) if hasattr(model, "alpha") else None,
        "iv_rmse_bps": rmse,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }


# ---------------------------------------------------------------------------
# European calibration and evaluation
# ---------------------------------------------------------------------------
def evaluate_european(model, day_df: pd.DataFrame, *, seed: int, cfg: CalibConfig, device,
                      B: int | None = None, test_mask: np.ndarray | None = None) -> dict:
    """IV-RMSE (bps) of the model's prices of the day's quotes on B paths (default cfg.B_eval) drawn from the
    evaluation seed (seed + 9999); test_mask restricts the scored quotes."""
    h, t_grid = time_grid(cfg, device)
    batch = QuoteBatch.from_frame(day_df, T_max=cfg.T_max, N=cfg.N, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + EVAL_SEED_OFFSET)
    with torch.no_grad():
        prices = mc_prices(model, t_grid, h, B or cfg.B_eval, gen, device, batch)
    return iv_rmse_bps(implied_vols(prices, batch), day_df["implied_vol"].to_numpy(np.float64),
                       day_df["split_q"].to_numpy(), test_mask)


def calibrate(day_df: pd.DataFrame, model_class: str, *, schedule: str, cfg: CalibConfig, device,
              sigma_max_mag: float | None = None, r_hist=None) -> dict:
    """Cold-start calibration of model_class to one day's European quotes under one schedule."""
    day = str(day_df["date"].iloc[0])
    seed = seed_from(day, model_class)
    torch.manual_seed(seed)
    model = make_model(model_class, sigma_max_mag=sigma_max_mag, r_hist=r_hist).to(device)
    init_from_day(model, day_df)

    h, t_grid = time_grid(cfg, device)
    batch = QuoteBatch.from_frame(day_df, T_max=cfg.T_max, N=cfg.N, device=device)
    train, test = schedule_masks(day_df, schedule)
    if not train.any() or (test is not None and not test.any()):
        raise RuntimeError(f"no training or no scored quotes on {day} under schedule ({schedule})")
    groups = loss_groups(day_df, train, by_maturity=(schedule == "d"), device=device)
    gen = torch.Generator(device=device)

    def loss_fn():
        gen.manual_seed(seed + 1)
        X, _ = model.simulate(t_grid, h, cfg.B_train, generator=gen, device=device)
        return price_log_loss(model_prices(X, batch), batch.market_price, groups)

    optimise(model, loss_fn, cfg)
    rmse = evaluate_european(model, day_df, seed=seed, cfg=cfg, device=device, test_mask=test)
    return result(model, model_class, day, seed, sigma_max_mag, rmse)


# ---------------------------------------------------------------------------
# Stored results
# ---------------------------------------------------------------------------
def save_result(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(payload, f)
    tmp.replace(path)


def load_result(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def rebuild(res: dict, device, *, r_hist=None) -> torch.nn.Module:
    """The calibrated model of a stored result, with its diffusion bound. For PDV, r_hist (trailing returns)
    replaces the stored ones when given."""
    state = dict(res["state_dict"])
    if res["model_class"] == "pdv":
        if r_hist is None:
            r_hist = state["r_hist"].numpy()
        state["r_hist"] = torch.as_tensor(np.asarray(r_hist), dtype=torch.float32)
    model = make_model(res["model_class"], sigma_max_mag=res["sigma_max_mag"], r_hist=r_hist)
    model.load_state_dict(state)
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Sweep over trading days (run_european.py, run_american_calibrate.py)
# ---------------------------------------------------------------------------
def _sweep_worker(job):
    american, symbol, schedule, model_class, name, day, day_dict, cfg_dict, sigma, r_hist, device = job
    out = result_path(symbol, schedule, name, day)
    if out.exists():
        return "skip", name, day, None
    if american:
        from calibrate_american import calibrate_american as fit
    else:
        fit = calibrate
    try:
        res = fit(pd.DataFrame(day_dict), model_class, schedule=schedule, cfg=CalibConfig(**cfg_dict),
                  device=torch.device(device), sigma_max_mag=sigma, r_hist=r_hist)
    except Exception as e:  # noqa: BLE001
        return "fail", name, day, f"{type(e).__name__}: {e}"
    save_result(out, {"model": name, **res})
    return "ok", name, day, None


def sweep_main(*, american: bool, description: str, default_workers: int) -> None:
    from pdv import PRESAMPLE_START, SPX_HISTORY_CSV, build_histories

    symbol = "SPY" if american else "SPXW"
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--schedule", choices=SCHEDULES, default="a")
    p.add_argument("--models", nargs="+", default=["rb", "rh", "nsde", "nfsde"],
                   help="make_model names (models.py)")
    p.add_argument("--sigma-max-mag", type=float, default=None,
                   help="diffusion bound c of the neural models (default: 3 for the Neural FSDE models, "
                        "12 for the Neural SDE models)")
    p.add_argument("--n-steps", type=int, default=CalibConfig.n_steps, help="Adam steps")
    p.add_argument("--tag", default="", help="suffix of the saved names (results/.../<model><tag>__<day>.pkl)")
    p.add_argument("--every-k-days", type=int, default=1, help="every k-th trading day")
    p.add_argument("--limit-days", type=int, default=0, help="the first n of the selected days")
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--device", default="cuda")
    p.add_argument("--spx-history", type=Path, default=SPX_HISTORY_CSV,
                   help="S&P 500 closes for PDV (pdv.py)")
    p.add_argument("--presample-start", default=PRESAMPLE_START,
                   help="first close of the PDV history before the option sample")
    args = p.parse_args()

    df = get_clean(symbol)
    days = trading_days(df)
    if args.every_k_days > 1:
        days = days[::args.every_k_days]
    if args.limit_days > 0:
        days = days[:args.limit_days]
    frames = day_frames(df)
    hist = (build_histories(df, days, american=american, path=args.spx_history,
                            presample_start=args.presample_start) if "pdv" in args.models else {})
    cfg_dict = dataclasses.asdict(CalibConfig(n_steps=args.n_steps))

    jobs = []
    for day in days:
        for m in args.models:
            name = m + args.tag
            if not result_path(symbol, args.schedule, name, day).exists():
                jobs.append((american, symbol, args.schedule, m, name, day, frames[day], cfg_dict,
                             args.sigma_max_mag, hist.get(day), args.device))
    print(f"[{symbol} ({args.schedule})] {len(args.models)} models x {len(days)} days, {len(jobs)} to run",
          flush=True)

    t0, counts = time.time(), {"ok": 0, "skip": 0, "fail": 0}

    def log(r):
        counts[r[0]] += 1
        if r[0] == "fail":
            print(f"FAIL {r[1]} {r[2]}: {r[3]}", flush=True)
        done = sum(counts.values())
        if done % 8 == 0 or done == len(jobs):
            print(f"[{time.time() - t0:7.0f}s] {done}/{len(jobs)} {counts}", flush=True)

    if args.workers <= 1:
        for j in jobs:
            log(_sweep_worker(j))
    else:
        with mp.get_context("spawn").Pool(processes=args.workers) as pool:
            for r in pool.imap_unordered(_sweep_worker, jobs, chunksize=1):
                log(r)
    print(f"[{symbol} ({args.schedule})] done: {counts} in {time.time() - t0:.0f}s", flush=True)
