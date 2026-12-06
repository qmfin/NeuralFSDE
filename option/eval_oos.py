"""
Schedule (b) of Section 4.3, day-ahead out-of-sample pricing: the stored schedule-(a) calibration of trading day t
prices the quotes of the next trading day t+1 with day t's parameters, without re-calibration.

    SPXW  the day-t model, with its complete calibrated state, prices day t+1's European quotes (calibrate.py)
    SPY   the day-t model prices day t+1's American quotes by least-squares Monte Carlo with a new regression, the
          spot S_0 and carry r - q of day t+1's quoted forwards and day t+1's mean risk-free rate
          (calibrate_american.py)
    PDV   keeps its day-t parameters; its averages start from the trailing returns of day t+1 (those stored with
          its schedule-(a) calibration of day t+1)

Each re-pricing uses 32,768 paths from the evaluation seed of the day-t fit (its seed + 9999).

    python eval_oos.py --symbol SPXW                       # rb rh nsde nfsde
    python eval_oos.py --symbol SPY --models pdv nsde_noanchor nfsde_noanchor

reads results/<SYMBOL>/a/<name>__<t>.pkl and writes results/<SYMBOL>/b/<name>__<t>.pkl with the fields model,
model_class, date (t), date_eval (t+1), seed, sigma_max_mag and iv_rmse_bps (all-quadrant and per-quadrant IV-RMSE
in basis points on day t+1).
"""
from __future__ import annotations

import argparse
import dataclasses
import multiprocessing as mp
import sys
import time
from pathlib import Path

import pandas as pd
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from calibrate import CalibConfig, load_result, rebuild, save_result  # noqa: E402
from data import day_frames, get_clean, result_path, trading_days  # noqa: E402

AMERICAN = {"SPXW": False, "SPY": True}


def _worker(job):
    symbol, name, day_t, day_tp1, day_dict_tp1, cfg_dict, device = job
    out = result_path(symbol, "b", name, day_t)
    if out.exists():
        return "skip", name, day_t, None
    src = result_path(symbol, "a", name, day_t)
    if not src.exists():
        return "missing", name, day_t, None
    res = load_result(src)
    r_hist = None
    if res["model_class"] == "pdv":
        nxt = result_path(symbol, "a", name, day_tp1)
        if not nxt.exists():
            return "missing", name, day_t, None
        r_hist = load_result(nxt)["state_dict"]["r_hist"].numpy()
    dev = torch.device(device)
    cfg = CalibConfig(**cfg_dict)
    try:
        model = rebuild(res, dev, r_hist=r_hist)
        day_df = pd.DataFrame(day_dict_tp1)
        if AMERICAN[symbol]:
            from calibrate_american import evaluate_american
            rmse = evaluate_american(model, day_df, seed=res["seed"], cfg=cfg, device=dev)
        else:
            from calibrate import evaluate_european
            rmse = evaluate_european(model, day_df, seed=res["seed"], cfg=cfg, device=dev)
    except Exception as e:  # noqa: BLE001
        return "fail", name, day_t, f"{type(e).__name__}: {e}"
    save_result(out, {"model": name, "model_class": res["model_class"], "date": day_t, "date_eval": day_tp1,
                      "seed": res["seed"], "sigma_max_mag": res["sigma_max_mag"], "iv_rmse_bps": rmse})
    return "ok", name, day_t, None


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--symbol", choices=sorted(AMERICAN), required=True)
    p.add_argument("--models", nargs="+", default=["rb", "rh", "nsde", "nfsde"],
                   help="saved names of the schedule-(a) calibrations")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    df = get_clean(args.symbol)
    days = trading_days(df)
    frames = day_frames(df)
    cfg_dict = dataclasses.asdict(CalibConfig())
    jobs = [(args.symbol, name, t, tp1, frames[tp1], cfg_dict, args.device)
            for t, tp1 in zip(days[:-1], days[1:]) for name in args.models
            if not result_path(args.symbol, "b", name, t).exists()]
    print(f"[{args.symbol} (b)] {len(args.models)} models x {len(days) - 1} day pairs, {len(jobs)} to run",
          flush=True)

    t0, counts = time.time(), {"ok": 0, "skip": 0, "missing": 0, "fail": 0}

    def log(r):
        counts[r[0]] += 1
        if r[0] == "fail":
            print(f"FAIL {r[1]} {r[2]}: {r[3]}", flush=True)
        done = sum(counts.values())
        if done % 16 == 0 or done == len(jobs):
            print(f"[{time.time() - t0:7.0f}s] {done}/{len(jobs)} {counts}", flush=True)

    if args.workers <= 1:
        for j in jobs:
            log(_worker(j))
    else:
        with mp.get_context("spawn").Pool(processes=args.workers) as pool:
            for r in pool.imap_unordered(_worker, jobs, chunksize=1):
                log(r)
    print(f"[{args.symbol} (b)] done: {counts} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
