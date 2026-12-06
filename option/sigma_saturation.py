"""
Is the neural diffusion held at its bound? (Appendix D.4, first paragraph, and the "at bound" column of Table 18.)

Both neural models bound the diffusion of L = log V as sigma_phi(L) = c tanh(.). The Euler-Maruyama scheme
multiplies the diffusion of the newest noise by w0 = h^(alpha - 1/2) / Gamma(alpha), so at a learned alpha < 1 the
Neural FSDE reaches a given one-step noise with a smaller |sigma_phi| than the memoryless model.

For every day on which both SPXW schedule-(a) populations have a calibration, the two fitted models are rebuilt
(with their stored bounds) and simulate 1,024 log-variance paths on the calibration grid (N = 128, one year) with
the same draws (seed 1000 + the day's position in the list of days). At the visited states L_0, ..., L_{N-1}:
    sat99          share of states with |tanh(.)| > 0.99, i.e. at the bound
    |sigma_phi|    median over the states
    one-step noise median |sigma_phi| x w0
Printed per model: the share of all visited states at the bound (the mean of the daily shares, every day having
the same number of states), the median daily share, the number of days whose share is below 0.01, and the median
over days of the daily median |sigma_phi|. For the pair: the ratio of the second model's one-step noise to the
first's (median, 10th and 90th percentiles over days), and the |sigma_phi| the first model would need to match
the second's one-step noise (median over days, share of days above the first model's bound).

    python sigma_saturation.py --names nsde_cap3 nfsde                 # common bound c = 3, all days
    python sigma_saturation.py --names nsde_cap6 nfsde_cap6 --every-k-days 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from calibrate import CalibConfig, load_result, rebuild  # noqa: E402
from data import get_clean, result_path, trading_days  # noqa: E402

PATHS = 1024


@torch.no_grad()
def diagnose(m, seed: int) -> dict:
    cfg = CalibConfig()
    N = cfg.N
    g = torch.Generator().manual_seed(seed)
    t_grid = torch.linspace(0.0, cfg.T_max, N + 1)
    h = torch.tensor(cfg.T_max / N)
    Z = torch.randn(PATHS, N, 1, generator=g)
    L = torch.log(m.variance(t_grid, h, Z))
    states = L[:, :N].reshape(-1, 1)
    sig = m.sigma(t_grid[:N].repeat(PATHS), states).reshape(-1)
    alpha = float(m.alpha)
    w0 = float(h) ** (alpha - 0.5) / math.gamma(alpha)
    med_sig = float(sig.abs().median())
    return {"sat99": float(((sig / m.sigma.max_mag).abs() > 0.99).float().mean()),
            "med_abs_sigma": med_sig, "w0": w0, "onestep": med_sig * w0}


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--names", nargs=2, required=True, metavar=("FIRST", "SECOND"),
                   help="saved names of the two SPXW schedule-(a) populations, the memoryless one first")
    p.add_argument("--every-k-days", type=int, default=1, help="every k-th trading day")
    p.add_argument("--out", type=Path, default=None, help="JSON file for the per-day values and the summary")
    args = p.parse_args()

    first, second = args.names
    days = [d for d in trading_days(get_clean("SPXW"))[::args.every_k_days]
            if all(result_path("SPXW", "a", n, d).exists() for n in args.names)]
    print(f"[sigma_saturation] {len(days)} days with {first} and {second}", flush=True)
    rows, bounds = [], {}
    for i, d in enumerate(days):
        row = {"day": d}
        for n in args.names:
            res = load_result(result_path("SPXW", "a", n, d))
            bounds[n] = res["sigma_max_mag"]
            row[n] = diagnose(rebuild(res, torch.device("cpu")), seed=1000 + i)
        rows.append(row)

    def col(n, key):
        return np.array([r[n][key] for r in rows])

    summary = {"n_days": len(rows)}
    for n in args.names:
        summary[n] = {"bound": bounds[n],
                      "share_at_bound": float(col(n, "sat99").mean()),
                      "median_daily_share_at_bound": float(np.median(col(n, "sat99"))),
                      "days_share_below_0.01": int((col(n, "sat99") < 0.01).sum()),
                      "median_abs_sigma": float(np.median(col(n, "med_abs_sigma")))}
    ratio = col(second, "onestep") / col(first, "onestep")
    need = col(second, "onestep") / col(first, "w0")
    summary["onestep_ratio_second_over_first"] = {"median": float(np.median(ratio)),
                                                  "p10": float(np.quantile(ratio, 0.1)),
                                                  "p90": float(np.quantile(ratio, 0.9))}
    summary["first_sigma_to_match_second"] = {"median": float(np.median(need)),
                                              "share_of_days_above_bound": float((need > bounds[first]).mean())}
    print(json.dumps(summary, indent=1))
    if args.out:
        args.out.write_text(json.dumps({"per_day": rows, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
