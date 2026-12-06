"""Significance tests for the COVID-19 rolling-origin comparisons at h = 7
(Appendix C.1, Tables 8 and 9).

The unit of inference is the weekly forecast origin (16 per slice): the
three seeds of an origin share its data window and are not independent. For
a pairing (A, B) and a (slice, channel) cell, with SE the squared h = 7
forecast error of each (origin, seed) run:

  1. Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample
     correction on the seed-averaged differential d_o = mean_s (SE_A - SE_B),
     o = 16 origins in time order: lag-0 variance with h_eff = 1 (origins
     are 7 days apart at h = 7, so the forecasts do not overlap), two-sided
     p from t_{n-1}. A 6-lag HAC variant with h = 7 checks robustness; where
     its rectangular long-run variance is not positive, Bartlett weights are
     used instead.
  2. Origin-clustered paired bootstrap of the median-RMSE difference
     sqrt(median SE_A) - sqrt(median SE_B) over the 48 (origin, seed) runs:
     the 16 origins are resampled with replacement, each keeping its three
     seeds; B = 10,000 resamples. Every (pairing, cell) draws its resamples
     from a fresh numpy default_rng(42), so an interval does not depend on
     which other cells are computed.
  3. Exact two-sided sign test on the 16 differentials d_o.

Holm's step-down adjustment is applied to the lag-0 DM p-values over the
eight cells of each pairing. Negative statistics favour A. Persistence enters
through the persistence errors stored in every metrics.json, repeated over
the three seeds of an origin.

Pairings: the four pairings of Table 8 (Neural FSDE vs Neural SDE, Neural
FSDE vs Persistence, Parametric FSDE vs Persistence, Neural FSDE vs
Parametric FSDE), and each added baseline vs the Neural FSDE and vs the
Parametric FSDE (Table 9). Pairings with a method whose runs are incomplete
are skipped.

Inputs: the per-run ``metrics.json`` files of ``run_real_rolling.py``
(param, nfsde, nsde; N = 60) in ``data/rolling`` and of ``run_baselines.py``
in ``data/baselines``, found as
``<root>/<slice>_<method>_o<origin>_s<seed>/metrics.json``. Output: the
printed tables and ``data/significance.json``.

    python significance.py
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from scipy.stats import t as t_dist

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import ORIGINS, SEEDS, SLICE_LABELS, SLICE_NAMES  # noqa: E402

DATA_DIR = CODE_DIR / "data"
ROOTS = [DATA_DIR / "rolling", DATA_DIR / "baselines"]
OUT_PATH = DATA_DIR / "significance.json"

CHANNELS = ["cases", "deaths"]
HORIZON = 7
N_BOOT = 10000

LABEL = {"param": "Parametric FSDE", "nfsde": "Neural FSDE",
         "nsde": "Neural SDE", "persistence": "Persistence",
         "ncde": "Neural CDE", "sve": "Neural SVE", "arfima": "ARFIMA",
         "lstm": "LSTM", "transformer": "Transformer", "chronos": "Chronos",
         "timesfm": "TimesFM"}
BASELINES = ["ncde", "sve", "arfima", "lstm", "transformer", "chronos",
             "timesfm"]
FSDE_PAIRINGS = [("nfsde_vs_nsde", "nfsde", "nsde"),
                 ("nfsde_vs_pers", "nfsde", "persistence"),
                 ("param_vs_pers", "param", "persistence"),
                 ("nfsde_vs_param", "nfsde", "param")]
PAIRINGS = ([(f"{b}_vs_nfsde", b, "nfsde") for b in BASELINES]
            + [(f"{b}_vs_param", b, "param") for b in BASELINES]
            + FSDE_PAIRINGS)

TAG_RE = re.compile(r"^(?P<slice>.+)_(?P<method>[a-z]+)_o(?P<origin>\d+)"
                    r"_s(?P<seed>\d+)$")


def load(roots):
    """Squared errors SE[(slice, channel, method, origin, seed)] and
    persistence errors PERS[(slice, channel, origin)] at h = HORIZON."""
    se, pers = {}, {}
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            match = TAG_RE.match(d.name)
            if match is None or not (d / "metrics.json").exists():
                continue
            slc, m = match["slice"], match["method"]
            o, s = int(match["origin"]), int(match["seed"])
            with open(d / "metrics.json") as f:
                met = json.load(f)
            for ch in CHANNELS:
                se[(slc, ch, m, o, s)] = met[f"{ch}_h{HORIZON}_se"]
                pers[(slc, ch, o)] = met[f"persistence_{ch}_h{HORIZON}_se"]
    return se, pers


def autocovariance(d, k):
    n = len(d)
    dc = d - d.mean()
    return float(np.dot(dc[k:], dc[: n - k]) / n)


def hln_factor(n, h):
    """Harvey-Leybourne-Newbold (1997) small-sample correction factor."""
    return math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)


def dm_test(d, h, lags):
    """HLN-corrected Diebold-Mariano test on the loss differential d.
    lags = 0: iid variance; lags = L: rectangular HAC truncated at L, with
    the Bartlett fallback if that long-run variance is not positive."""
    n = len(d)
    gamma0 = autocovariance(d, 0)
    bartlett = False
    if lags == 0:
        lrv = gamma0
    else:
        lrv = gamma0 + 2.0 * sum(autocovariance(d, k) for k in range(1, lags + 1))
        if lrv <= 0.0:
            bartlett = True
            lrv = gamma0 + 2.0 * sum((1.0 - k / (lags + 1)) * autocovariance(d, k)
                                     for k in range(1, lags + 1))
    if lrv <= 0.0:
        return {"t": math.nan, "p": math.nan, "bartlett": bartlett}
    t = float(d.mean()) / math.sqrt(lrv / n) * hln_factor(n, h)
    return {"t": t, "p": 2.0 * float(t_dist.sf(abs(t), df=n - 1)),
            "bartlett": bartlett}


def med_rmse(x):
    return math.sqrt(float(np.median(x)))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def compare_cell(A, B):
    """All three tests for one cell; A, B are (origins, seeds) SE arrays."""
    n = A.shape[0]
    d = (A - B).mean(axis=1)
    dm0, dm6 = dm_test(d, 1, 0), dm_test(d, 7, 6)
    point = med_rmse(A.ravel()) - med_rmse(B.ravel())
    idx = np.random.default_rng(42).integers(0, n, size=(N_BOOT, n))
    boots = np.array([med_rmse(A[i].ravel()) - med_rmse(B[i].ravel())
                      for i in idx])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    k, m = int((d < 0).sum()), int((d != 0).sum())
    return {"med_rmse_A": med_rmse(A.ravel()), "med_rmse_B": med_rmse(B.ravel()),
            "delta": point, "ci95": [float(lo), float(hi)],
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "dm_t": dm0["t"], "dm_p": dm0["p"], "dm_hac6_p": dm6["p"],
            "dm_hac6_bartlett": dm6["bartlett"], "sign_A_lower": k,
            "sign_n": m,
            "sign_p": float(binomtest(k, m, 0.5).pvalue) if m else math.nan}


def run_tests(se, pers):
    def complete(m):
        return m == "persistence" or all(
            (slc, ch, m, o, s) in se for slc in SLICE_NAMES for ch in CHANNELS
            for o in ORIGINS for s in SEEDS)

    res = {}
    for key, a, b in PAIRINGS:
        missing = [m for m in (a, b) if not complete(m)]
        if missing:
            print(f"skip {key}: incomplete runs for {missing}")
            continue
        cells = []
        for slc in SLICE_NAMES:
            for ch in CHANNELS:
                def mat(m):
                    if m == "persistence":
                        return np.array([[pers[(slc, ch, o)]] * len(SEEDS)
                                         for o in ORIGINS])
                    return np.array([[se[(slc, ch, m, o, s)] for s in SEEDS]
                                     for o in ORIGINS])
                cells.append({"slice": slc, "channel": ch,
                              **compare_cell(mat(a), mat(b))})
        for c, q in zip(cells, holm([c["dm_p"] for c in cells])):
            c["dm_p_holm8"] = q
        res[key] = {"A": a, "B": b, "cells": cells}
    return res


def direction_counts(cells):
    """Cells with A's median RMSE lower, and cells significant at 5% as
    (favouring A, favouring B) under DM, the clustered CI and the sign test."""
    lower = sum(c["delta"] < 0 for c in cells)
    dm = (sum(c["dm_p"] < 0.05 and c["dm_t"] < 0 for c in cells),
          sum(c["dm_p"] < 0.05 and c["dm_t"] > 0 for c in cells))
    ci = (sum(c["ci95"][1] < 0 for c in cells),
          sum(c["ci95"][0] > 0 for c in cells))
    sg = (sum(c["sign_p"] < 0.05 and 2 * c["sign_A_lower"] > c["sign_n"]
              for c in cells),
          sum(c["sign_p"] < 0.05 and 2 * c["sign_A_lower"] < c["sign_n"]
              for c in cells))
    return (f"{lower}/{len(cells)}", f"{dm[0]}/{dm[1]}", f"{ci[0]}/{ci[1]}",
            f"{sg[0]}/{sg[1]}")


def report(res):
    fsde = [k for k, _, _ in FSDE_PAIRINGS if k in res]
    if fsde:
        print("\nDiebold-Mariano (HLN, lag 0), pairings of Table 8: t, p "
              "[HAC-6 p]; negative t favours the first-named method")
        cells = [(s, c) for s in SLICE_NAMES for c in CHANNELS]
        for i, (slc, ch) in enumerate(cells):
            row = f"{SLICE_LABELS[slc]:<9} {ch:<6}"
            for k in fsde:
                c = res[k]["cells"][i]
                row += f" | {c['dm_t']:+6.2f} {c['dm_p']:.3f} [{c['dm_hac6_p']:.3f}]"
            print(row)
        print("columns: " + ", ".join(
            f"{LABEL[res[k]['A']]} vs {LABEL[res[k]['B']]}" for k in fsde))

    print("\nPer pairing: cells with A lower | significant at 5% as "
          "(favouring A / favouring B): DM, clustered CI, sign test")
    for key, r in res.items():
        lower, dm, ci, sg = direction_counts(r["cells"])
        print(f"  {LABEL[r['A']] + ' vs ' + LABEL[r['B']]:<36} lower {lower}"
              f"  DM {dm}  CI {ci}  sign {sg}")

    print("\nCells significant under any test (Delta = median-RMSE "
          "difference A - B):")
    for key, r in res.items():
        for c in r["cells"]:
            if not (c["dm_p"] < 0.05 or c["ci_excludes_zero"]
                    or c["sign_p"] < 0.05):
                continue
            print(f"  {LABEL[r['A']]} vs {LABEL[r['B']]}, "
                  f"{SLICE_LABELS[c['slice']]} {c['channel']}: "
                  f"Delta {c['delta']:+.4g} [{c['ci95'][0]:+.4g}, "
                  f"{c['ci95'][1]:+.4g}]  DM t {c['dm_t']:+.2f} "
                  f"p {c['dm_p']:.3f} (Holm {c['dm_p_holm8']:.3f})  "
                  f"sign {c['sign_A_lower']}/{c['sign_n']} "
                  f"p {c['sign_p']:.3f}")


def main():
    argparse.ArgumentParser(
        description="Significance tests of the COVID-19 comparisons at h = 7 "
                    "(Appendix C.1, Tables 8 and 9), read from data/rolling "
                    "and data/baselines.").parse_args()

    se, pers = load(ROOTS)
    res = run_tests(se, pers)
    report(res)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"horizon": HORIZON, "n_boot": N_BOOT, "pairings": res}, f,
                  indent=1)
    print(f"\nsaved {OUT_PATH}")


if __name__ == "__main__":
    main()
