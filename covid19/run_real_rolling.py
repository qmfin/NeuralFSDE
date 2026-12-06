"""Rolling-origin sweep of the three calibrated COVID-19 models of Section 4.2
on the data slices of ``protocol.py``.

    param : Parametric FSDE (``train_real_window.py``)
    nfsde : Neural FSDE, 3-D latent state (``train_freeform_window.py``)
    nsde  : Neural SDE, the same model with χ = 1

Main study (Table 1, Appendix C.1, Appendix C.2): 3 models × 4 slices × 16
weekly origins 60, 67, ..., 165 × 3 seeds = 576 calibrations, each on the
60-day window ending at the origin, writing forecast errors at h = 7 and 14.

    python run_real_rolling.py

Window-length sensitivity (Appendix C.5, Table 12): US Winter at N = 90 and
120 on the seven origins >= 119 that admit a 120-day window; the N = 60
column is the main study on the same origins.

    python run_real_rolling.py --N 90  --slices United_States_winter --min_origin 119
    python run_real_rolling.py --N 120 --slices United_States_winter --min_origin 119

Each calibration writes ``metrics.json`` to
``data/rolling/<slice>_<model>_o<origin>_s<seed>/`` for N = 60 and to
``data/rolling_N<N>/...`` otherwise; ``summary.json`` at the output root
collects the runs and is rewritten after each one; runs whose metrics.json
exists are skipped. With ``--workers K`` the calibrations run K at a time,
each in a fresh process. The trainers use CUDA when it is available.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import ORIGINS, SEEDS, SLICE_NAMES, WINDOW_DAYS  # noqa: E402
from train_real_window import train_real_window  # noqa: E402
from train_freeform_window import train_freeform_window  # noqa: E402

DATA_DIR = CODE_DIR / "data"
SLICE_DIR = DATA_DIR / "real"

MODELS = ["param", "nfsde", "nsde"]


def default_out_root(N: int) -> Path:
    return DATA_DIR / ("rolling" if N == WINDOW_DAYS else f"rolling_N{N}")


def run_one(job: tuple) -> dict:
    model, slice_name, origin, seed, N, out_root = job
    tag = f"{slice_name}_{model}_o{origin}_s{seed}"
    out_dir = Path(out_root) / tag
    if (out_dir / "metrics.json").exists():
        with open(out_dir / "metrics.json") as f:
            return {"tag": tag, "skipped": True, **json.load(f)}
    common = dict(slice_path=SLICE_DIR / f"{slice_name}.npz", origin=origin,
                  seed=seed, N=N, out_dir=out_dir)
    try:
        if model == "param":
            m = train_real_window(**common)
        else:
            m = train_freeform_window(config=model, **common)
    except Exception as e:
        print(f"  {tag} failed: {e}", flush=True)
        return {"tag": tag, "ok": False, "error": str(e)}
    return {"tag": tag, **m}


def main():
    p = argparse.ArgumentParser(
        description="Rolling-origin sweep of the Parametric FSDE, Neural FSDE "
                    "and Neural SDE (Section 4.2; window study: Appendix C.5).")
    p.add_argument("--N", type=int, default=WINDOW_DAYS,
                   help="calibration window in days")
    p.add_argument("--slices", nargs="+", default=SLICE_NAMES,
                   choices=SLICE_NAMES)
    p.add_argument("--min_origin", type=int, default=None,
                   help="keep only the origins >= this day")
    p.add_argument("--workers", type=int, default=1,
                   help="calibrations run in parallel, each in a fresh process")
    args = p.parse_args()

    origins = [o for o in ORIGINS
               if args.min_origin is None or o >= args.min_origin]
    out_root = default_out_root(args.N)
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [
        (model, slc, o, sd, args.N, out_root)
        for model in MODELS
        for slc in args.slices
        for o in origins
        for sd in SEEDS
    ]
    total = len(jobs)
    print(f"Running {total} calibrations with {args.workers} worker(s) "
          f"({len(MODELS)} models × {len(args.slices)} slices × "
          f"{len(origins)} origins × {len(SEEDS)} seeds), N={args.N}, "
          f"out_root={out_root}", flush=True)

    summary = []
    t_start = time.time()

    def record(res: dict) -> None:
        summary.append(res)
        status = ("failed" if res.get("ok") is False
                  else "skipped" if res.get("skipped") else "done")
        print(f"[{len(summary)}/{total}] {res['tag']} {status} "
              f"(elapsed {time.time()-t_start:.1f}s)", flush=True)
        with open(out_root / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(run_one, jobs):
                record(res)
    else:
        for job in jobs:
            record(run_one(job))

    print(f"\nALL DONE in {time.time()-t_start:.1f}s "
          f"({(time.time()-t_start)/3600:.1f} h)")


if __name__ == "__main__":
    main()
