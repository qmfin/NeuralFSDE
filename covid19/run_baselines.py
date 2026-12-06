"""Rolling-origin sweep of the seven added COVID-19 baselines (Appendix C.1,
Table 7) under the protocol of ``run_real_rolling.py``: 4 data slices × 16
weekly origins 60, 67, ..., 165 × 3 seeds, 60-day windows (last 7 days for
inner validation), forecast horizons h = 7 and 14.

    lstm, transformer, ncde : baselines_window.py
    sve                     : sve_window.py        (Neural SVE)
    arfima                  : arfima_window.py     (needs statsmodels)
    chronos, timesfm        : foundation_window.py (pretrained, zero-shot;
                              need chronos-forecasting and timesfm)

7 × 192 = 1344 runs. ARFIMA, Chronos and TimesFM are deterministic, so their
three seed directories hold identical numbers; each pretrained model is
loaded once and every (slice, origin) forecast is written to all seed
directories.

Each run writes ``data/baselines/<slice>_<method>_o<origin>_s<seed>/
metrics.json``; ``data/baselines/summary.json`` collects the runs and is
rewritten after each one; runs whose metrics.json exists are skipped.
``--workers K`` runs K of the fitted methods at a time, each in a fresh
process; the pretrained models then run in this process.

Every method runs on CPU (this script hides the GPU): LSTM, Transformer,
Neural CDE and Chronos with one intra-op thread, the Neural SVE and TimesFM
with two; ARFIMA leaves the NumPy and SciPy threading at its default.

    python run_baselines.py --workers 24
    python run_baselines.py --methods arfima chronos timesfm
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; before torch initialises

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from protocol import ORIGINS, SEEDS, SLICE_NAMES  # noqa: E402

DATA_DIR = CODE_DIR / "data"
SLICE_DIR = DATA_DIR / "real"
OUT_ROOT = DATA_DIR / "baselines"

FITTED = ["lstm", "transformer", "ncde", "sve", "arfima"]
ZERO_SHOT = ["chronos", "timesfm"]
METHODS = FITTED + ZERO_SHOT
# Methods that need a package outside the locked environment:
# method -> (import name, package name).
OPTIONAL_PACKAGE = {
    "arfima": ("statsmodels", "statsmodels"),
    "chronos": ("chronos", "chronos-forecasting"),
    "timesfm": ("timesfm", "timesfm"),
}


def check_packages(methods: list[str]) -> None:
    """Stop with a message naming the missing packages of the requested
    methods."""
    missing = [(m, OPTIONAL_PACKAGE[m][1]) for m in methods
               if m in OPTIONAL_PACKAGE
               and importlib.util.find_spec(OPTIONAL_PACKAGE[m][0]) is None]
    if missing:
        lines = "\n".join(f"  {m}: needs the package {pkg}" for m, pkg in missing)
        packages = " ".join(f"--with {pkg}" for _, pkg in missing)
        raise SystemExit(f"Missing packages for the requested methods:\n{lines}\n"
                         f"Install them, for example with uv run {packages} "
                         f"python run_baselines.py ..., or leave these methods "
                         f"out of --methods.")


def run_one(job: tuple) -> dict:
    """Fit one of the FITTED methods on one (slice, origin, seed)."""
    method, slice_name, origin, seed, out_root = job
    tag = f"{slice_name}_{method}_o{origin}_s{seed}"
    out_dir = Path(out_root) / tag
    if (out_dir / "metrics.json").exists():
        with open(out_dir / "metrics.json") as f:
            return {"tag": tag, "skipped": True, **json.load(f)}
    common = dict(slice_path=SLICE_DIR / f"{slice_name}.npz", origin=origin,
                  seed=seed, out_dir=out_dir)
    try:
        if method in ("lstm", "transformer", "ncde"):
            from baselines_window import train_baseline_window
            m = train_baseline_window(config=method, **common)
        elif method == "sve":
            from sve_window import train_sve_window
            m = train_sve_window(**common)
        elif method == "arfima":
            from arfima_window import train_arfima_window
            m = train_arfima_window(**common)
        else:
            raise ValueError(f"Unknown fitted method: {method}")
    except Exception as e:
        print(f"  {tag} failed: {e}", flush=True)
        return {"tag": tag, "ok": False, "error": str(e)}
    return {"tag": tag, **m}


def run_zero_shot(method, out_root, record) -> None:
    """Load the pretrained model once; forecast each (slice, origin) and
    write the (deterministic) result to every seed directory."""
    from foundation_window import forecast_window, load_model, write_out
    from train_freeform_window import load_slice

    model = None
    for slice_name in SLICE_NAMES:
        slc = load_slice(SLICE_DIR / f"{slice_name}.npz")
        for origin in ORIGINS:
            tags = {s: f"{slice_name}_{method}_o{origin}_s{s}" for s in SEEDS}
            todo = [s for s in SEEDS
                    if not (out_root / tags[s] / "metrics.json").exists()]
            for s in SEEDS:
                if s not in todo:
                    with open(out_root / tags[s] / "metrics.json") as f:
                        record({"tag": tags[s], "skipped": True,
                                **json.load(f)})
            if not todo:
                continue
            if model is None:
                model = load_model(method)
            try:
                metrics = forecast_window(method, model, slc, origin)
            except Exception as e:
                print(f"  {slice_name}_{method}_o{origin} failed: {e}",
                      flush=True)
                for s in todo:
                    record({"tag": tags[s], "ok": False, "error": str(e)})
                continue
            for s in todo:
                m = {**metrics, "seed": int(s)}
                write_out(out_root / tags[s], m)
                record({"tag": tags[s], **m})


def main():
    p = argparse.ArgumentParser(
        description="Rolling-origin sweep of the seven added COVID-19 "
                    "baselines (Appendix C.1).")
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--workers", type=int, default=1,
                   help="fitted calibrations run in parallel, each in a "
                        "fresh process")
    args = p.parse_args()

    fitted = [m for m in METHODS if m in args.methods and m in FITTED]
    zero_shot = [m for m in METHODS if m in args.methods and m in ZERO_SHOT]
    check_packages(fitted + zero_shot)

    out_root = OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = [
        (m, slc, o, sd, out_root)
        for m in fitted
        for slc in SLICE_NAMES
        for o in ORIGINS
        for sd in SEEDS
    ]
    total = (len(fitted) + len(zero_shot)) * (
        len(SLICE_NAMES) * len(ORIGINS) * len(SEEDS))
    print(f"Running {total} runs ({fitted + zero_shot} × "
          f"{len(SLICE_NAMES)} slices × {len(ORIGINS)} origins × "
          f"{len(SEEDS)} seeds), out_root={out_root}", flush=True)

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

    if args.workers > 1 and jobs:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
            for res in pool.imap_unordered(run_one, jobs):
                record(res)
    else:
        for job in jobs:
            record(run_one(job))

    for m in zero_shot:
        run_zero_shot(m, out_root, record)

    print(f"\nALL DONE in {time.time()-t_start:.1f}s "
          f"({(time.time()-t_start)/3600:.1f} h)")


if __name__ == "__main__":
    main()
