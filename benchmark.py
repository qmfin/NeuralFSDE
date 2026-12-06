"""
Adjoint vs. autograd (Section 4.1 and Appendix A).

First checks the adjoint gradients against PyTorch autograd at five values of α
in [0.63, 0.98] and prints the errors (Section 4.1: agreement to about 1e-6).
Then benchmarks wall-clock time (median of three timed iterations after a
warm-up) and peak GPU memory of the forward and backward pass of both methods
across the number of steps N, the number of paths B and the hidden width H, and
saves Figures 2–4 as _outputs/bench_vs_{N,B,H}.pdf.

With --split, instead reports the forward and backward wall-clock times
separately (median of five iterations after two warm-up runs) and the peak
memory of both methods at the four sweep points of Table 3, and saves them to
_outputs/bench_split.json (per setting: fwd_ms, bwd_ms, total_ms and peak_mb of
each method, and the ratios bwd_speedup, total_speedup and mem_ratio; at
N = 1024 these give the 44x memory and 5x speed of Section 4.1).

Usage:
    uv run python benchmark.py
    uv run python benchmark.py --split
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from nfsde import Net, adjoint_solve

OUT_DIR = Path(__file__).resolve().parent / "_outputs"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")


# =============================================================================
# Pure-autograd reference solver. Same EM scheme as FSDEAdjoint but builds a
# full computation graph so PyTorch handles backward. Used to validate the
# adjoint gradients and to provide a fair time/memory baseline.
# =============================================================================
def autograd_solve(mu_net, sigma_net, t, h, x0, Z, unnormalized_alpha):
    B, D = x0.shape
    N = Z.shape[1]
    device = x0.device

    alpha = 0.5 + 0.5 * torch.sigmoid(unnormalized_alpha)
    gamma_alpha = torch.lgamma(alpha).exp()
    gamma_alpha_plus1 = torch.lgamma(alpha + 1).exp()
    i = torch.arange(N, dtype=torch.float32, device=device)

    weights_drift = (h ** alpha) * ((i + 1) ** alpha - i ** alpha) / gamma_alpha_plus1
    weights_diffusion = (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / gamma_alpha

    Y_list = [x0]
    mu_list, sig_z_list = [], []
    for j in range(N):
        mu_j = mu_net(t[j], Y_list[j])
        sig_z_j = sigma_net(t[j], Y_list[j]) * Z[:, j, :]
        mu_list.append(mu_j)
        sig_z_list.append(sig_z_j)

        # Vectorise the inner sum so we don't build N nested ops per step.
        mu_stack = torch.stack(mu_list, dim=1)        # (B, j+1, D)
        sig_stack = torch.stack(sig_z_list, dim=1)
        wd = weights_drift[: j + 1].flip(0).view(1, -1, 1)
        ws = weights_diffusion[: j + 1].flip(0).view(1, -1, 1)
        drift_sum = (wd * mu_stack).sum(dim=1)
        diff_sum = (ws * sig_stack).sum(dim=1)
        Y_list.append(x0 + drift_sum + diff_sum)
    return torch.stack(Y_list, dim=1)


# =============================================================================
# Gradient verification.
# =============================================================================
def verify_gradients():
    """Run both methods on identical inputs and confirm every gradient matches."""
    print("\n" + "=" * 72)
    print("GRADIENT VERIFICATION  (adjoint vs autograd)")
    print("=" * 72)

    rows = []
    torch.manual_seed(0)
    for u_alpha_val in [-1.0, 0.0, 0.5, 1.5, 3.0]:
        # The autograd reference runs in float64; the adjoint computes in
        # float32 whatever the input dtype, which sets the precision floor.
        dtype = torch.float64
        B, D, N, T = 4, 3, 12, 0.5

        mu_net = Net(1 + D, 16, D).to(dtype=dtype, device=DEVICE)
        sig_net = Net(1 + D, 16, D).to(dtype=dtype, device=DEVICE)

        h = torch.tensor(T / N, dtype=dtype, device=DEVICE)
        t = torch.linspace(0, T, N + 1, dtype=dtype, device=DEVICE)
        x0 = torch.randn(B, D, dtype=dtype, device=DEVICE)
        Z = torch.randn(B, N, D, dtype=dtype, device=DEVICE)
        u_alpha = torch.tensor(u_alpha_val, dtype=dtype, device=DEVICE)

        # adjoint copy
        mu_a = Net(1 + D, 16, D).to(dtype=dtype, device=DEVICE)
        sig_a = Net(1 + D, 16, D).to(dtype=dtype, device=DEVICE)
        mu_a.load_state_dict(mu_net.state_dict())
        sig_a.load_state_dict(sig_net.state_dict())
        x0_a = x0.clone().requires_grad_(True)
        u_a = u_alpha.clone().requires_grad_(True)
        Y_a = adjoint_solve(mu_a, sig_a, t, h, x0_a, Z, u_a)
        loss_a = (Y_a ** 2).sum()
        loss_a.backward()

        # autograd reference
        x0_b = x0.clone().requires_grad_(True)
        u_b = u_alpha.clone().requires_grad_(True)
        Y_b = autograd_solve(mu_net, sig_net, t, h, x0_b, Z, u_b)
        loss_b = (Y_b ** 2).sum()
        loss_b.backward()

        e_fwd = (Y_a - Y_b).abs().max().item()
        e_x0 = (x0_a.grad - x0_b.grad).abs().max().item()
        e_alpha = (u_a.grad - u_b.grad).abs().item()
        rel_alpha = e_alpha / max(abs(u_b.grad.item()), 1e-12)
        e_theta = max(
            (pa.grad - pb.grad).abs().max().item()
            for pa, pb in zip(mu_a.parameters(), mu_net.parameters())
        )
        e_phi = max(
            (pa.grad - pb.grad).abs().max().item()
            for pa, pb in zip(sig_a.parameters(), sig_net.parameters())
        )
        alpha_v = 0.5 + 0.5 * float(torch.sigmoid(u_alpha).item())
        rows.append((u_alpha_val, alpha_v, e_fwd, e_x0, rel_alpha, e_theta, e_phi))

    print(f"\n{'u_alpha':>8} {'alpha':>7} {'fwd':>10} {'g_x0':>10} "
          f"{'g_alpha rel':>12} {'g_theta':>10} {'g_phi':>10}")
    all_ok = True
    for u, a, ef, ex, ea, et, ep in rows:
        print(f"{u:8.2f} {a:7.4f} {ef:10.2e} {ex:10.2e} {ea:12.2e} "
              f"{et:10.2e} {ep:10.2e}")
        if max(ef, ex, ea, et, ep) > 1e-4:
            all_ok = False
    print("\nResult:", "PASS" if all_ok else "FAIL")
    return all_ok


# =============================================================================
# Benchmark utilities.
# =============================================================================
@dataclass
class Result:
    fwd_ms: float
    bwd_ms: float
    peak_mb: float
    oom: bool = False


def _peak_mb_reset():
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb_read():
    if DEVICE.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1024 ** 2
    return float("nan")


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def time_method(method: str, mu_net, sig_net, x0, Z, h, t, u_alpha,
                n_warmup=1, n_iter=3) -> Result:
    """Run a method; return the median time and the peak memory of fwd + bwd."""
    try:
        for _ in range(n_warmup):
            x0_ = x0.detach().clone().requires_grad_(True)
            u_ = u_alpha.detach().clone().requires_grad_(True)
            for p in mu_net.parameters():
                if p.grad is not None:
                    p.grad = None
            for p in sig_net.parameters():
                if p.grad is not None:
                    p.grad = None
            if method == "adjoint":
                Y = adjoint_solve(mu_net, sig_net, t, h, x0_, Z, u_)
            else:
                Y = autograd_solve(mu_net, sig_net, t, h, x0_, Z, u_)
            (Y ** 2).sum().backward()
            del Y
        _sync()

        fwd_times = []
        bwd_times = []
        _peak_mb_reset()

        for _ in range(n_iter):
            x0_ = x0.detach().clone().requires_grad_(True)
            u_ = u_alpha.detach().clone().requires_grad_(True)
            for p in mu_net.parameters():
                if p.grad is not None:
                    p.grad = None
            for p in sig_net.parameters():
                if p.grad is not None:
                    p.grad = None

            _sync()
            t0 = time.perf_counter()
            if method == "adjoint":
                Y = adjoint_solve(mu_net, sig_net, t, h, x0_, Z, u_)
            else:
                Y = autograd_solve(mu_net, sig_net, t, h, x0_, Z, u_)
            _sync()
            t1 = time.perf_counter()
            loss = (Y ** 2).sum()
            loss.backward()
            _sync()
            t2 = time.perf_counter()

            fwd_times.append((t1 - t0) * 1e3)
            bwd_times.append((t2 - t1) * 1e3)
            del Y, loss

        peak = _peak_mb_read()
        return Result(
            fwd_ms=float(np.median(fwd_times)),
            bwd_ms=float(np.median(bwd_times)),
            peak_mb=peak,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return Result(fwd_ms=float("nan"), bwd_ms=float("nan"),
                      peak_mb=float("nan"), oom=True)
    finally:
        gc.collect()
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()


def make_inputs(B, D, N, T, hidden, seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    mu_net = Net(1 + D, hidden, D).to(dtype=dtype, device=DEVICE)
    sig_net = Net(1 + D, hidden, D).to(dtype=dtype, device=DEVICE)
    x0 = torch.randn(B, D, dtype=dtype, device=DEVICE)
    Z = torch.randn(B, N, D, dtype=dtype, device=DEVICE)
    h = torch.tensor(T / N, dtype=dtype, device=DEVICE)
    t = torch.linspace(0, T, N + 1, dtype=dtype, device=DEVICE)
    u_alpha = torch.tensor(0.7, dtype=dtype, device=DEVICE)
    return mu_net, sig_net, x0, Z, h, t, u_alpha


# =============================================================================
# Sweeps.
# =============================================================================
def sweep_N(N_values, B=64, D=4, hidden=64, T=1.0):
    print("\n--- Sweep over N (timesteps), B={}, D={}, hidden={} ---".format(B, D, hidden))
    results = {"adjoint": [], "autograd": []}
    for N in N_values:
        for method in ["autograd", "adjoint"]:
            args = make_inputs(B, D, N, T, hidden)
            r = time_method(method, *args)
            results[method].append(r)
            tag = "OOM" if r.oom else f"{r.fwd_ms+r.bwd_ms:7.1f}ms / {r.peak_mb:7.1f}MB"
            print(f"  N={N:5d}  {method:8s}  {tag}")
    return results


def sweep_B(B_values, N=128, D=4, hidden=64, T=1.0):
    print("\n--- Sweep over B (batch), N={}, D={}, hidden={} ---".format(N, D, hidden))
    results = {"adjoint": [], "autograd": []}
    for B in B_values:
        for method in ["autograd", "adjoint"]:
            args = make_inputs(B, D, N, T, hidden)
            r = time_method(method, *args)
            results[method].append(r)
            tag = "OOM" if r.oom else f"{r.fwd_ms+r.bwd_ms:7.1f}ms / {r.peak_mb:7.1f}MB"
            print(f"  B={B:5d}  {method:8s}  {tag}")
    return results


def sweep_H(H_values, N=128, B=64, D=4, T=1.0):
    print("\n--- Sweep over hidden width, N={}, B={}, D={} ---".format(N, B, D))
    results = {"adjoint": [], "autograd": []}
    for H in H_values:
        for method in ["autograd", "adjoint"]:
            args = make_inputs(B, D, N, T, H)
            r = time_method(method, *args)
            results[method].append(r)
            tag = "OOM" if r.oom else f"{r.fwd_ms+r.bwd_ms:7.1f}ms / {r.peak_mb:7.1f}MB"
            print(f"  H={H:5d}  {method:8s}  {tag}")
    return results


# =============================================================================
# Forward/backward split at the canonical sweep points.
# =============================================================================
SPLIT_SETTINGS = [
    # (label, B, D, N, hidden)
    ("N=128, B=64, H=64 (base)", 64, 4, 128, 64),
    ("N=1024, B=64, H=64",       64, 4, 1024, 64),
    ("N=128, B=1024, H=64",      1024, 4, 128, 64),
    ("N=128, B=64, H=512",       64, 4, 128, 512),
]


def split_setting(label, B, D, N, hidden, T=1.0, n_warmup=2, n_iter=5) -> dict:
    """Forward, backward and total time and peak memory of both methods."""
    print(f"\n=== {label} (B={B}, D={D}, N={N}, hidden={hidden}) ===")
    out = {"label": label, "B": B, "D": D, "N": N, "hidden": hidden}
    for method in ["autograd", "adjoint"]:
        args = make_inputs(B, D, N, T, hidden)
        r = time_method(method, *args, n_warmup=n_warmup, n_iter=n_iter)
        if r.oom:
            print(f"  {method:8s} OOM")
            out[method] = {"fwd_ms": None, "bwd_ms": None, "total_ms": None,
                           "peak_mb": None, "oom": True}
        else:
            tot = r.fwd_ms + r.bwd_ms
            print(f"  {method:8s} fwd={r.fwd_ms:8.2f} ms  bwd={r.bwd_ms:8.2f} ms  "
                  f"tot={tot:8.2f} ms  peak={r.peak_mb:8.1f} MB")
            out[method] = {
                "fwd_ms": r.fwd_ms,
                "bwd_ms": r.bwd_ms,
                "total_ms": tot,
                "peak_mb": r.peak_mb,
                "oom": False,
            }
    # Speed-up ratios (autograd/adjoint), if both finished
    if not out["autograd"].get("oom") and not out["adjoint"].get("oom"):
        out["fwd_speedup"] = out["autograd"]["fwd_ms"] / out["adjoint"]["fwd_ms"]
        out["bwd_speedup"] = out["autograd"]["bwd_ms"] / out["adjoint"]["bwd_ms"]
        out["total_speedup"] = out["autograd"]["total_ms"] / out["adjoint"]["total_ms"]
        out["mem_ratio"] = out["autograd"]["peak_mb"] / out["adjoint"]["peak_mb"]
    return out


def run_split():
    print("\n" + "=" * 72)
    print("FORWARD / BACKWARD SPLIT at the canonical sweep points")
    print("=" * 72)
    results = [split_setting(*s) for s in SPLIT_SETTINGS]
    path = OUT_DIR / "bench_split.json"
    path.write_text(json.dumps({"results": results}, indent=2))
    print(f"\nsaved {path}")


# =============================================================================
# Plotting.
# =============================================================================
def plot_sweep(xs, results, xlabel, fname, log_x=True):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    def _series(rs, attr):
        return [getattr(r, attr) if not r.oom else float("nan") for r in rs]

    # Time
    ax = axes[0]
    ax.plot(xs, _series(results["autograd"], "fwd_ms"), "o--", color="C0", alpha=0.5,
            label="autograd fwd")
    ax.plot(xs, [a + b for a, b in zip(_series(results["autograd"], "fwd_ms"),
                                       _series(results["autograd"], "bwd_ms"))],
            "o-", color="C0", label="autograd fwd+bwd")
    ax.plot(xs, _series(results["adjoint"], "fwd_ms"), "s--", color="C1", alpha=0.5,
            label="adjoint fwd")
    ax.plot(xs, [a + b for a, b in zip(_series(results["adjoint"], "fwd_ms"),
                                       _series(results["adjoint"], "bwd_ms"))],
            "s-", color="C1", label="adjoint fwd+bwd")
    if log_x:
        ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Wall-clock time (ms)")
    ax.set_title("Time")
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(fontsize=8)

    # Memory
    ax = axes[1]
    ax.plot(xs, _series(results["autograd"], "peak_mb"), "o-", color="C0",
            label="autograd")
    ax.plot(xs, _series(results["adjoint"], "peak_mb"), "s-", color="C1",
            label="adjoint")
    if log_x:
        ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Peak GPU memory (MB)")
    ax.set_title("Memory")
    ax.grid(True, which="both", ls=":", lw=0.5)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"saved {fname}")
    plt.close(fig)


# =============================================================================
# Main.
# =============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", action="store_true",
                        help="only time forward and backward separately at "
                             "the four sweep points of Table 3")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.split:
        run_split()
        return

    ok = verify_gradients()
    if not ok:
        print("ABORTING: gradient verification failed.")
        return

    print("\n" + "=" * 72)
    print("BENCHMARK: time and peak memory")
    print("=" * 72)

    # N sweep (B=64, hidden=64)
    N_values = [16, 32, 64, 128, 256, 512, 1024]
    res_N = sweep_N(N_values, B=64, hidden=64)
    plot_sweep(N_values, res_N, "Number of time steps N",
               str(OUT_DIR / "bench_vs_N.pdf"))

    # B sweep (N=128, hidden=64)
    B_values = [16, 32, 64, 128, 256, 512, 1024]
    res_B = sweep_B(B_values, N=128, hidden=64)
    plot_sweep(B_values, res_B, "Batch size B",
               str(OUT_DIR / "bench_vs_B.pdf"))

    # H sweep (N=128, B=64)
    H_values = [16, 32, 64, 128, 256, 512]
    res_H = sweep_H(H_values, N=128, B=64)
    plot_sweep(H_values, res_H, "Hidden width H",
               str(OUT_DIR / "bench_vs_H.pdf"))

    print("\nDone.")


if __name__ == "__main__":
    main()
