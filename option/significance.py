"""
Paired comparisons of two option-pricing populations (Appendix D.1, Table 15; the same statistics serve the
optimisation-budget, diffusion-bound and memory x anchor comparisons of Appendices D.3, D.4 and D.5).

The pairing unit is the trading day. Over the days on which both populations have a finite all-quadrant
IV-RMSE (with --common-with, the days on which every listed population has one as well):
    statistic   med(A) - med(B) in basis points (negative favours A)
    interval    paired bootstrap: 10,000 resamples of the days with replacement, keeping each day's pair together;
                the 2.5% and 97.5% empirical quantiles
    sign test   exact two-sided binomial test of the number of days on which A is strictly below B (ties
                dropped), null probability 1/2

The resampled day indices come from numpy's default_rng(42). By default one stream serves all comparisons of a call,
in the order of the --pair arguments; --fresh-stream starts a new default_rng(42) stream for every comparison.

    python significance.py --pair SPXW a nfsde rh --pair SPXW a nfsde nsde
    python significance.py --fresh-stream --common-with rb rh nsde nfsde nsde_noanchor nfsde_noanchor \\
                           --pair SPY d nfsde nsde --pair SPY d nfsde_noanchor nsde_noanchor

Each --pair is SYMBOL SCHEDULE A B, with SCHEDULE one of a, b, c, d and A, B saved model names
(results/<SYMBOL>/<SCHEDULE>/<name>__<day>.pkl). Printed per comparison: the number of days, both medians, the
median difference with its 95% interval, the number of days on which A is lower and the sign-test p-value.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

OPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPT_DIR))

from data import RESULTS_DIR  # noqa: E402

N_BOOT = 10_000
SEED = 42


def per_day_bps(symbol: str, schedule: str, name: str) -> dict[str, float]:
    """{day: all-quadrant IV-RMSE (bps)} of one saved population, finite values only."""
    out = {}
    for p in sorted((RESULTS_DIR / symbol / schedule).glob(f"{name}__*.pkl")):
        with open(p, "rb") as f:
            r = pickle.load(f)
        v = float(r["iv_rmse_bps"]["all"])
        if math.isfinite(v):
            out[r["date"]] = v
    return out


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """med(a) - med(b) and its 95% paired-bootstrap interval."""
    n = len(a)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boots = np.array([np.median(a[i]) - np.median(b[i]) for i in idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(np.median(a) - np.median(b)), float(lo), float(hi)


def sign_test(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """(days with a < b, days with a != b, exact two-sided binomial p-value)."""
    n_a, n_b = int(np.sum(a < b)), int(np.sum(a > b))
    if n_a + n_b == 0:
        return 0, 0, float("nan")
    return n_a, n_a + n_b, float(binomtest(n_a, n_a + n_b, p=0.5, alternative="two-sided").pvalue)


def compare(a_days: dict, b_days: dict, rng: np.random.Generator, restrict: set | None = None) -> dict:
    common = set(a_days) & set(b_days)
    if restrict is not None:
        common &= restrict
    common = sorted(common)
    if not common:
        return {"n_days": 0}
    a = np.array([a_days[d] for d in common])
    b = np.array([b_days[d] for d in common])
    point, lo, hi = paired_bootstrap(a, b, rng)
    n_lower, n_nonzero, p = sign_test(a, b)
    return {"n_days": len(common), "median_A_bps": float(np.median(a)), "median_B_bps": float(np.median(b)),
            "med_diff_bps": point, "ci95_bps": [lo, hi], "A_lower_days": n_lower, "n_nonzero": n_nonzero,
            "sign_p": p}


def main():
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--pair", nargs=4, action="append", required=True, metavar=("SYMBOL", "SCHEDULE", "A", "B"))
    p.add_argument("--common-with", nargs="+", default=None, metavar="NAME",
                   help="restrict every comparison to the days on which these populations (of the comparison's "
                        "symbol and schedule) have a finite IV-RMSE")
    p.add_argument("--fresh-stream", action="store_true",
                   help="start a new default_rng(42) stream for every comparison")
    p.add_argument("--out", type=Path, default=None, help="JSON file for the results")
    args = p.parse_args()

    rng = np.random.default_rng(SEED)
    results = []
    for symbol, schedule, a_name, b_name in args.pair:
        if args.fresh_stream:
            rng = np.random.default_rng(SEED)
        restrict = None
        if args.common_with:
            restrict = set.intersection(*(set(per_day_bps(symbol, schedule, n)) for n in args.common_with))
        r = compare(per_day_bps(symbol, schedule, a_name), per_day_bps(symbol, schedule, b_name), rng, restrict)
        r.update(symbol=symbol, schedule=schedule, A=a_name, B=b_name)
        results.append(r)
        if r["n_days"]:
            lo, hi = r["ci95_bps"]
            print(f"{symbol} ({schedule}) {a_name} - {b_name}: n={r['n_days']}  medians {r['median_A_bps']:.1f} / "
                  f"{r['median_B_bps']:.1f}  diff {r['med_diff_bps']:+.1f} [{lo:+.1f}, {hi:+.1f}]  "
                  f"A lower on {r['A_lower_days']}/{r['n_nonzero']} days (p={r['sign_p']:.2g})")
        else:
            print(f"{symbol} ({schedule}) {a_name} - {b_name}: no common days")
    if args.out:
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
