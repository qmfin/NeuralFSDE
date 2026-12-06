"""
Synthetic χ-recovery study (Appendix C.3, Table 11, Figures 9 and 10).

For each configuration in {parametric_fsde, hybrid, full_neural, neural_sde}
and each true order χ* in {0.6, 0.75, 0.9}, ``train.train`` simulates the
truth from Bonyah's model and fits the configuration (settings in
``train.py``). Each run writes ``data/synth/<config>_alpha<χ*>/metrics.json``
and ``history.npz``; runs whose metrics.json exists are skipped. The table
printed at the end, also saved as ``data/synth/summary.json``, gives the
columns of Table 11.

The trainer uses CUDA when it is available.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from train import train  # noqa: E402

OUT_ROOT = CODE_DIR / "data" / "synth"
ALPHAS = [0.6, 0.75, 0.9]
CONFIGS = ["parametric_fsde", "hybrid", "full_neural", "neural_sde"]


def main():
    argparse.ArgumentParser(
        description="Synthetic χ-recovery study (Appendix C.3): 4 configurations "
                    "× 3 true orders, outputs in data/synth/.").parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = []
    for cfg in CONFIGS:
        for a in ALPHAS:
            tag = f"{cfg}_alpha{a:.2f}"
            metrics_path = OUT_ROOT / tag / "metrics.json"
            if metrics_path.exists():
                with open(metrics_path) as f:
                    summary.append({"tag": tag, **json.load(f)})
                continue
            metrics = train(config=cfg, alpha_true=a, out_dir=OUT_ROOT / tag)
            summary.append({"tag": tag, **metrics})
            with open(OUT_ROOT / "summary.json", "w") as f:
                json.dump(summary, f, indent=2)
    with open(OUT_ROOT / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{'run':28s} {'χ*':>5} {'χ final':>8} {'|error|':>8} "
          f"{'sliced 1-W loss':>16}")
    for m in summary:
        print(f"{m['tag']:28s} {m['alpha_true']:>5.2f} {m['alpha_final']:>8.4f} "
              f"{m['alpha_err']:>8.4f} {m['eval_loss']:>16.4f}")


if __name__ == "__main__":
    main()
