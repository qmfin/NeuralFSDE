"""
Sensitivity of the American IV-RMSE to the least-squares Monte Carlo settings (Appendix D.2): the polynomial
degree p of the regression basis (all monomials of total degree at most p), the number K of lagged variances in it
and the number of paths B.

The calibrated parameters are held fixed and only the pricing is redone. For each SPY day, the model's SPXW
schedule-(a) calibration of the same day (results/SPXW/a/<model>__<day>.pkl) is rebuilt with its diffusion bound,
its level parameters (L0, log_V0, log_xi0_knots) are set from the SPY quotes (models.init_from_day), and the SPY
quotes are priced by LSM on B paths from the seed 2024, with the day's SPY forward curve and mean risk-free rate,
then inverted with Bjerksund-Stensland 2002. One setting is varied at a time from (p, K, B) = (2, 3, 4096):
p = 3; K = 2 and 5; B = 2048 and 8192. Printed: the median over days of the all-quadrant IV-RMSE (bps) of every
configuration and its difference from the first.

    python lsm_sensitivity.py                      # the anchor-free Neural FSDE on 50 SPY days from the 201st
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from data import day_frames, get_clean, result_path, trading_days  # noqa: E402

# (label, lag_K, poly_deg, B)
CONFIGS = [
    ("p=2, K=3, B=4096", 3, 2, 4096),
    ("p=3", 3, 3, 4096),
    ("K=2", 2, 2, 4096),
    ("K=5", 5, 2, 4096),
    ("B=2048", 3, 2, 2048),
    ("B=8192", 3, 2, 8192),
]
LEVEL_PARAMETERS = {"L0", "log_V0", "log_xi0_knots"}


def _reprice(arg):
    """All-quadrant IV-RMSE (bps) of one SPY day under one configuration, or None without an SPXW calibration."""
    name, day, day_dict, lag_K, poly_deg, B, device_str = arg
    import torch
    from bs import newton_iv_bs2002
    from calibrate import CalibConfig, load_result, time_grid
    from models import init_from_day, make_model
    from pricer_european import iv_rmse_bps
    from pricer_lsm import fit_forward_curve, lsm_price

    src = result_path("SPXW", "a", name, day)
    if not src.exists():
        return None
    res = load_result(src)
    device = torch.device(device_str)
    day_df = pd.DataFrame(day_dict)
    model = make_model(res["model_class"], sigma_max_mag=res["sigma_max_mag"]).to(device)
    init_from_day(model, day_df)
    state = model.state_dict()
    state.update({k: v.to(device) for k, v in res["state_dict"].items()
                  if k.split(".")[-1] not in LEVEL_PARAMETERS})
    model.load_state_dict(state)
    model.eval()

    S0, rmq = fit_forward_curve(day_df)
    h, t_grid = time_grid(CalibConfig(), device)
    K = torch.tensor(day_df["strike"].to_numpy(np.float64), dtype=torch.float32, device=device)
    tau = torch.tensor(day_df["tau"].to_numpy(np.float64), dtype=torch.float32, device=device)
    is_call = torch.tensor(day_df["is_call"].to_numpy() == 1, dtype=torch.bool, device=device)
    with torch.no_grad():
        gen = torch.Generator(device=device)
        gen.manual_seed(2024)
        X, V = model.simulate(t_grid, h, B, generator=gen, device=device)
        prices = lsm_price(X, V, S0 * torch.exp(rmq * t_grid), t_grid, K, tau, is_call,
                           float(day_df["rate"].mean()), lag_K=lag_K, poly_deg=poly_deg)
    iv = newton_iv_bs2002(prices.cpu().numpy().astype(np.float64), S0, day_df["strike"].to_numpy(np.float64),
                          day_df["tau"].to_numpy(np.float64), day_df["rate"].to_numpy(np.float64), rmq,
                          day_df["is_call"].to_numpy() == 1)
    return iv_rmse_bps(iv, day_df["implied_vol"].to_numpy(np.float64), day_df["split_q"].to_numpy())["all"]


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--model", default="nfsde_noanchor", help="saved name of the SPXW schedule-(a) calibrations")
    p.add_argument("--n-days", type=int, default=50, help="consecutive SPY trading days")
    p.add_argument("--start-idx", type=int, default=200, help="position of the first day")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=None, help="JSON file for the medians")
    args = p.parse_args()

    df = get_clean("SPY")
    days = trading_days(df)[args.start_idx:args.start_idx + args.n_days]
    frames = day_frames(df)
    print(f"[lsm_sensitivity] {len(days)} SPY days from {days[0]} to {days[-1]}", flush=True)
    medians = {}
    for label, lag_K, poly_deg, B in CONFIGS:
        jobs = [(args.model, d, frames[d], lag_K, poly_deg, B, args.device) for d in days]
        if args.workers <= 1:
            rs = [_reprice(j) for j in jobs]
        else:
            with mp.get_context("spawn").Pool(processes=args.workers) as pool:
                rs = pool.map(_reprice, jobs, chunksize=1)
        rs = [r for r in rs if r is not None and np.isfinite(r)]
        medians[label] = float(np.median(rs))
        print(f"[{label}] {len(rs)} days, median IV-RMSE {medians[label]:.1f} bps", flush=True)
    base = medians[CONFIGS[0][0]]
    for label, *_ in CONFIGS[1:]:
        print(f"{label:<8} {medians[label] - base:+.1f} bps")
    if args.out:
        args.out.write_text(json.dumps({"model": args.model, "days": days, "median_iv_rmse_bps": medians},
                                       indent=2))


if __name__ == "__main__":
    main()
