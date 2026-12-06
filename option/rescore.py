"""
Monte Carlo error of the evaluation (Appendix D.2, Table 16): the stored schedule-(a) calibrations are re-scored
with B evaluation paths, each with its own evaluation seed (seed + 9999) and without re-calibrating, on every
eighth trading day, over the days on which every listed model has a calibration.

    python rescore.py --symbol SPXW --out rescore_SPXW.json
    python rescore.py --symbol SPY --out rescore_SPY.json

For every B the script prints the median all-quadrant IV-RMSE (bps) of each model, the Neural FSDE's median minus
those of rough Heston and of the Neural SDE, and the number of days on which the Neural FSDE is below each other
model; --out writes the per-day values {model: {B: {day: bps}}}. European prices average the payoffs in float64
over chunks of paths, and LSM prices with more than 8,192 paths are computed in chunks of options, as in the
final evaluation of every calibration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from calibrate import CalibConfig, evaluate_european, load_result, rebuild  # noqa: E402
from calibrate_american import evaluate_american  # noqa: E402
from data import get_clean, result_path, trading_days  # noqa: E402

MODELS = ["rb", "rh", "pdv", "nsde_noanchor", "nfsde_noanchor", "nsde", "nfsde"]
B_VALUES = [2 ** 13, 2 ** 15, 2 ** 16, 2 ** 17]


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--symbol", choices=["SPXW", "SPY"], required=True)
    p.add_argument("--models", nargs="+", default=MODELS, help="saved names of the schedule-(a) calibrations")
    p.add_argument("--B", nargs="+", type=int, default=B_VALUES, help="numbers of evaluation paths")
    p.add_argument("--every-k-days", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=None, help="JSON file for the per-day values")
    args = p.parse_args()

    df = get_clean(args.symbol)
    american = args.symbol == "SPY"
    device = torch.device(args.device)
    cfg = CalibConfig()
    days = [d for d in trading_days(df)[::args.every_k_days]
            if all(result_path(args.symbol, "a", m, d).exists() for m in args.models)]
    print(f"[rescore {args.symbol}] {len(days)} days on which all of {args.models} have a calibration", flush=True)

    evaluate = evaluate_american if american else evaluate_european
    values = {m: {B: {} for B in args.B} for m in args.models}
    for i, d in enumerate(days):
        day_df = df[df["date"] == d].reset_index(drop=True)
        for m in args.models:
            res = load_result(result_path(args.symbol, "a", m, d))
            model = rebuild(res, device)
            for B in args.B:
                values[m][B][d] = evaluate(model, day_df, seed=res["seed"], cfg=cfg, device=device, B=B)["all"]
        print(f"  day {i + 1}/{len(days)} {d}", flush=True)

    for B in args.B:
        med = {m: float(np.median([values[m][B][d] for d in days])) for m in args.models}
        print(f"B = {B}: " + "  ".join(f"{m} {med[m]:.1f}" for m in args.models))
        if "nfsde" in med:
            for other in ("rh", "nsde"):
                if other in med:
                    print(f"    nfsde - {other}: {med['nfsde'] - med[other]:+.1f}")
            below = {m: sum(values["nfsde"][B][d] < values[m][B][d] for d in days)
                     for m in args.models if m != "nfsde"}
            print("    days with nfsde below: " + "  ".join(f"{m} {n}/{len(days)}" for m, n in below.items()))
    if args.out:
        args.out.write_text(json.dumps({m: {str(B): v for B, v in bv.items()} for m, bv in values.items()},
                                       indent=1))


if __name__ == "__main__":
    main()
