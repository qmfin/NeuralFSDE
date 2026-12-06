# Reproducing the paper

This file lists the data each experiment needs, the commands, and the output field and statistic that
give every result of *Neural Fractional Stochastic Differential Equations* (NeurIPS 2026). Section,
table and figure numbers refer to the paper.

## Files

```
nfsde.py                    Caputo FSDE: Euler-Maruyama scheme and discrete adjoint (Section 3)
toy_sanity.py               toy α-recovery (Section 4.1, Figure 1)
benchmark.py                adjoint vs. autograd: gradient check and benchmark (Section 4.1, Appendix A)
alpha_init_sensitivity.py   α-initialisation sensitivity (Appendix A.1)
verify_adjoint_sympy.py     symbolic check of the adjoint identities
numerics/                   Appendix B: convergence.py (B.2), pece.py (B.3), soe.py (B.4), grad_low_alpha.py (B.5)
covid19/                    Section 4.2 and Appendix C
    preprocess.py           daily data table -> the four data slices
    protocol.py             data slices, forecast origins, seeds, window and horizons
    model.py, bonyah_configs.py, simulate.py, train.py, run_synthetic.py
                            Bonyah's model, its configurations, and the synthetic study (Appendix C.3)
    train_real_window.py    Parametric FSDE on one window
    train_freeform_window.py
                            Neural FSDE and Neural SDE on one window
    run_real_rolling.py     rolling-origin sweep (Section 4.2, Appendix C.5)
    baselines_window.py, arfima_window.py, sve_window.py, foundation_window.py, run_baselines.py
                            the seven baselines of Appendix C.1
    significance.py         Diebold-Mariano tests, bootstrap intervals, sign tests (Appendix C.1)
option/                     Section 4.3 and Appendix D
    data.py                 dataset specification and filters
    models.py, pdv.py       rough Bergomi, rough Heston, Neural SDE, Neural FSDE; path-dependent volatility
    bs.py, pricer_european.py, pricer_lsm.py
                            Black-Scholes and Bjerksund-Stensland formulas, European and LSM pricing
    calibrate.py, calibrate_american.py
                            per-day calibration and evaluation
    run_european.py, run_american_calibrate.py
                            schedules (a), (c) and (d) on SPXW and SPY
    eval_oos.py             schedule (b)
    significance.py, sigma_saturation.py, rescore.py, lsm_sensitivity.py
                            paired comparisons and the analyses of Appendix D
```

## Environment and devices

Python 3.10 with PyTorch 2.5.1 (CUDA 12.1), managed by [`uv`](https://docs.astral.sh/uv/): `uv sync` installs
the versions pinned in `pyproject.toml` and `uv.lock`, and `uv run python <script>` runs a script. Three
COVID-19 baselines need extra packages (see below). The option scripts run on a CUDA GPU by default
(`--device`); the other scripts use one when it is available. Seeded runs reproduce exactly only on the same
hardware and software.

## Data

The data are not distributed with the code.

**COVID-19.** `covid19/preprocess.py` reads a CSV table with one row per region and day and the columns
`region`, `date` (YYYY-MM-DD), `cases_per_million` and `deaths_per_million` (new cases and deaths per million
people on that day), and writes the four data slices of Section 4.2 (`covid19/protocol.py`):

| Slice | Region | First day | Last day |
|---|---|---|---|
| United_Kingdom_alpha | United Kingdom | 2020-09-01 | 2021-02-28 |
| United_Kingdom_delta | United Kingdom | 2021-07-01 | 2021-12-31 |
| United_States_winter | United States | 2020-09-01 | 2021-02-28 |
| United_States_delta | United States | 2021-07-01 | 2021-12-31 |

The paper uses the Our World in Data table
(https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv, downloaded on
30 April 2026, SHA-256 `8473d0f0fdf962e1ffbd5b85b18726fc96a49bab109e271186c339725a12b10c`), with the columns
`location`, `date`, `new_cases_smoothed_per_million` and `new_deaths_smoothed_per_million` (the command is
given below).

**Options.** `option/data.py` reads one end-of-day file per instrument, `option/data/SPXW.csv.gz` (European
S&P 500 weekly index options) and `option/data/SPY.csv.gz` (American options on the SPDR S&P 500 ETF), with one
row per trading day and option contract and the columns

| Column | Meaning |
|---|---|
| `date` | trading day, YYYY-MM-DD |
| `expiration` | expiration date, YYYY-MM-DD |
| `option_type` | `C` (call) or `P` (put) |
| `strike` | strike price |
| `price` | end-of-day option price |
| `volume` | number of contracts traded on the day |
| `forward` | forward price of the underlying for the expiration |
| `rate` | risk-free rate to the expiration, continuously compounded, decimal |
| `implied_vol` | market implied volatility, decimal: Black-Scholes on the forward for SPXW; Bjerksund-Stensland 2002 for SPY, with the day's spot and carry fitted to the quoted forwards and the quote's rate |

The loader derives the time to maturity τ = days / 365 and the log-moneyness k = log(K/F), and keeps the
quotes of Section 4.3: 7 ≤ days ≤ 365, implied volatility in [0.03, 1.5], |k| ≤ 0.30, price ≥ 0.10,
out of the money. The paper's data (483 trading days, 11 March 2024 to 31 March 2026) come from WRDS.

**S&P 500 closes for PDV.** `option/data/spx_history.csv` with the columns `date` and `close` (daily closes of
the S&P 500 index from January 2021).

## Commands and results

Each run writes its own outputs (JSON, `metrics.json` or pickles); the tables and figures of the paper are
medians or other statistics of these outputs, as listed below.

### Section 4.1 and Appendices A and B: the method

| Result | Command | Output |
|---|---|---|
| Toy α-recovery, Figure 1 | `python toy_sanity.py` | `_outputs/toy_alpha_recovery.json`: `final_alpha` (α̂ = 0.7516). `_outputs/fsde_learned_dynamics.pdf`: the three panels of Figure 1; run `alpha_init_sensitivity.py` first to draw its 15 runs in the right panel |
| Adjoint gradients against autograd at five values of α in [0.63, 0.98] (Section 4.1) | `python benchmark.py` | printed errors of every gradient |
| Benchmark sweeps, Figures 2–4 | `python benchmark.py` | `_outputs/bench_vs_{N,B,H}.pdf` |
| Forward/backward split, Table 3; 44× memory and ≈5× time at N = 1024 (Section 4.1); 14× at B = 1024, 4× at H = 512 | `python benchmark.py --split` | `_outputs/bench_split.json`: per setting `fwd_ms`, `bwd_ms`, `total_ms`, `peak_mb` of each method, `mem_ratio`, `total_speedup`, `bwd_speedup` |
| Symbolic check of the adjoint identities (21 identities) | `python verify_adjoint_sympy.py` | one `PASS` line per identity |
| α-initialisation sensitivity, Table 4 and Figure 5 (Appendix A.1) | `python alpha_init_sensitivity.py` | `_outputs/alpha_init_sensitivity/alpha_init.json`: `summary[α_init]` (`alpha_mean`, `alpha_std`, `alpha_min`, `alpha_max`, `loss_mean`) and `trajectories` |
| Strong convergence, Figure 6 (Appendix B.2) | `python numerics/convergence.py` | `_outputs/convergence/convergence_results.json`: per α under `stochastic` and `drift_only`, `errs` (N = 64…2048), `naive_order`, `ref_corrected_order` |
| Predictor-corrector forward (Appendix B.3) | `python numerics/pece.py agree`, `python numerics/pece.py train` | `_outputs/pece/agree_results.json`: `fine_grid[α]` (`terminal_W1_EM_vs_PECE_sameZ`, `terminal_W1_noise_floor_PECE_Z1_vs_Z2`), `error_vs_N[α]["100"]` (`avgW1_EM`, `avgW1_PECE`); `_outputs/pece/train_pece_results.json`: `final_alpha` |
| Sum-of-exponentials kernel (Appendix B.4) | `python numerics/soe.py --stage S` for S in `weights`, `selftest`, `paths`, `timing`, `train` | `_outputs/soe/`: `weights.json` `max_rel_err`; `selftest.json` `alpha_grad_rel_diff`; `paths.json` `N100.max_abs_dev`, `N100.w1_floor_mean`; `timing.json` `exact_s`, `soe_s`, `slope_exact_tail4`, `slope_soe_tail4`; `train.json` `soe.final_alpha`, `exact.final_alpha` |
| Adjoint gradients near α = 1/2 (Appendix B.5) | `python numerics/grad_low_alpha.py` | `_outputs/grad_low_alpha/grad_low_alpha.json`: `forward_agreement_maxabs_at_0.55`; per α, `loss_adjoint` and `loss_autograd`, `rel_u_grad`, `rel_x0_grad`, `rel_mu_grads_max`, `rel_sig_grads_max`, `rel_u_grad_vs_fd` |

### Section 4.2 and Appendix C: COVID-19

All commands run from `covid19/`.

```
python preprocess.py --input owid-covid-data.csv --columns region=location \
    cases_per_million=new_cases_smoothed_per_million deaths_per_million=new_deaths_smoothed_per_million
python run_synthetic.py                                    # Appendix C.3
python run_real_rolling.py --workers 48                    # Section 4.2: 3 models x 4 slices x 16 origins × 3 seeds
python run_real_rolling.py --N 90  --slices United_States_winter --min_origin 119 --workers 24   # Appendix C.5
python run_real_rolling.py --N 120 --slices United_States_winter --min_origin 119 --workers 24
python run_baselines.py --workers 24 --methods lstm transformer ncde sve
uv run --with statsmodels==0.14.6 --with chronos-forecasting==2.3.1 --with timesfm==2.0.2 \
    python run_baselines.py --workers 24 --methods arfima chronos timesfm
python sve_window.py --check                               # the Neural SVE with Caputo kernels is the Neural FSDE
python significance.py                                     # Tables 8 and 9 and the Holm-adjusted p-values
```

The main study writes `data/rolling/<slice>_<model>_o<origin>_s<seed>/metrics.json` (models `param`,
`nfsde`, `nsde`), the window study `data/rolling_N90/` and `data/rolling_N120/`, the baselines
`data/baselines/<slice>_<method>_o<origin>_s<seed>/metrics.json`, and the synthetic study
`data/synth/`. Seeds are 0, 1 and 2; every calibration simulates the 60-day window and 14 days
beyond it.

| Result | Field and statistic |
|---|---|
| Table 1; first four rows of Table 7 | square root of the median, over the 48 runs of a cell (16 origins × 3 seeds), of `cases_h7_se` or `deaths_h7_se`; Persistence: `persistence_cases_h7_se`, `persistence_deaths_h7_se` |
| Table 6 | the same, with the square root of the mean of the same 48 values in parentheses |
| Figure 7 | the 48 values of `*_h7_se` of each cell |
| Figure 8 | median over the three seeds of `cases_h7_pred` at each origin t0, plotted at t0 + 7, over `cases_pm` of the slice file |
| Fractional order of the Parametric FSDE (Section 4.2; Table 10, last row) | `alpha_best` of the `param` runs: per-slice median and range over the 192 runs |
| Table 10 | per-slice median over the 48 `param` runs of `params_recovered` |
| Noise intensities (Appendix C.2) | `lambdas_recovered` |
| Anomalous forecasts (Section 4.2, Appendix C.1) | a run is anomalous at horizon h in {7, 14} if, for cases or deaths, `{channel}_h{h}_se` exceeds 100 times the largest `persistence_{channel}_h{h}_se` over the 16 origins of its slice and channel |
| Table 7 (baselines) | square root of the median of the 48 values of `*_h7_se` |
| ARFIMA differencing (Appendix C.1, 123 of 128 fits) | over one seed's 64 windows and two channels, the number of `arfima_d_method` in {`lw_diff`, `gph_diff`} |
| Neural SVE kernels (Appendix C.1) | over the 192 runs, the share with `sve_kernel_summary.drift_kernel_monotone_decreasing` and the median of `drift_kernel_at_lag["72"] / drift_kernel_at_lag["0"]` |
| Tables 8 and 9; intervals, sign tests and Holm-adjusted p-values | printed by `significance.py`; per cell in `data/significance.json` (`dm_t`, `dm_p`, `dm_hac6_p`, `ci95`, `ci_excludes_zero`, `sign_A_lower`, `sign_n`, `sign_p`, `dm_p_holm8`) |
| Table 12 and Figure 11 | square root of the median over the 21 US Winter runs (origins 123–165 × 3 seeds) of `*_h7_se`: N = 60 from `data/rolling/`, N = 90 and 120 from `data/rolling_N90/` and `data/rolling_N120/` |
| Table 11 | `data/synth/summary.json`: `alpha_final`, `alpha_err`, `eval_loss` |
| Recovered rate scalars (Appendix C.3) | `params_recovered` against `params_truth` |
| Figures 9 and 10 | `history.npz` of each synthetic run (`losses`, `alphas`; `t`, `Y_truth`, `Y_pred`) |

### Section 4.3 and Appendix D: option pricing

All commands run from `option/`. Each calibration is saved to
`results/<SYMBOL>/<schedule>/<name>__<YYYY-MM-DD>.pkl`, which holds `model`, `model_class`, `date`, `seed`,
`sigma_max_mag`, `final_alpha` (H + 1/2 for rough Bergomi), `iv_rmse_bps` (`all` and the quadrants
`short_near`, `short_far`, `long_near`, `long_far`) and `state_dict`. Unless stated otherwise, a reported
number is the median over trading days of `iv_rmse_bps["all"]`. The seed of a calibration is a hash of the
trading day and the model name (a `--tag` suffix does not change it); evaluations use 32,768 paths. In the
commands below, `$X` runs over the eight settings `SPXW a`, `SPXW b`, `SPXW c`, `SPXW d`, `SPY a`, `SPY b`,
`SPY c`, `SPY d`.

**Table 2, Tables 13 and 14, Figures 12 and 14, Table 21:**

```
python data.py                                  # dataset sizes of Section 4.3
for S in a c d; do
  python run_european.py         --schedule $S --models rb rh nsde nfsde pdv
  python run_american_calibrate.py --schedule $S --models rb rh nsde nfsde pdv
done
python eval_oos.py --symbol SPXW --models rb rh nsde nfsde pdv     # schedule (b)
python eval_oos.py --symbol SPY  --models rb rh nsde nfsde pdv
```

**Controls at the common diffusion bound c = 3** (Section 4.3; Appendices D.1, D.4 and D.5):

```
for S in a c d; do
  python run_european.py           --schedule $S --models nsde nsde_noanchor --sigma-max-mag 3 --tag _cap3
  python run_american_calibrate.py --schedule $S --models nsde nsde_noanchor --sigma-max-mag 3 --tag _cap3
done
python eval_oos.py --symbol SPXW --models nsde_cap3 nsde_noanchor_cap3
python eval_oos.py --symbol SPY  --models nsde_cap3 nsde_noanchor_cap3
```

The anchor-free models (Appendix D.5), the 200-step budget (Appendix D.3) and the Neural FSDE at c = 12
(Appendix D.4) are run in the same way: `--models nsde_noanchor nfsde_noanchor`; `--models rb rh nfsde
--n-steps 200 --tag _n200`; `--models nfsde --sigma-max-mag 12 --tag _cap12`; each on schedules a, c and d of
both runners, followed by `eval_oos.py` with the saved names.

| Result | Commands and statistic |
|---|---|
| Table 2 | median of `iv_rmse_bps["all"]` per model and setting |
| Tables 13 and 14 (per quadrant) | medians of `iv_rmse_bps["short_near"]`, `["short_far"]`, `["long_near"]`, `["long_far"]` |
| Figure 12 | the per-day values of SPXW (a) |
| Table 21 and Figure 14 | `final_alpha` of `nfsde` under (a), (c) and (d), and of `rb` and `rh` on the same days |
| Figure 13 | rebuild the SPXW (a) fits of 2025-01-07 with `calibrate.rebuild` and price that day's quotes with `pricer_european.mc_prices` and `implied_vols` |
| Table 15 | `python significance.py`, one call per row type: rough Heston and rough Bergomi rows in one call with, for each `$X` in turn, `--pair $X nfsde rh --pair $X nfsde nsde_cap3 --pair $X nfsde rb`; Neural SDE rows `--fresh-stream --pair $X nfsde nsde`; PDV rows in one call with `--pair $X nfsde pdv` for each `$X`. Fields: `med_diff_bps`, `ci95_bps`, `A_lower_days` of `n_nonzero`, `sign_p`, `n_days` |
| Section 4.3 and Appendix D.4: the bound accounts for 60–74% of the lead; D.1: at least 160 bps at c = 3 | `significance.py --fresh-stream` with the pairs (`nsde`, `nsde_cap3`), (`nfsde`, `nsde_cap3`) and (`nfsde`, `nsde`) on every setting, and the same with the `_noanchor` names |
| Appendix D.4, the Neural FSDE at c = 12 | `significance.py --fresh-stream` with (`nfsde_cap12`, `nsde`), (`nfsde_cap12`, `rh`) and (`nfsde_cap12`, `nfsde`) |
| Saturation diagnostic (Appendix D.4) | `python sigma_saturation.py --names nsde_cap3 nfsde`: `share_at_bound`, `median_abs_sigma`, `days_share_below_0.01`, `onestep_ratio_second_over_first`, `first_sigma_to_match_second` |
| Diffusion-bound pilots, Table 18 | for C in 6, 12, 24: `python run_european.py --schedule a --models nsde nfsde nsde_noanchor nfsde_noanchor --sigma-max-mag C --every-k-days 8 --tag _capC`; medians and gaps on the 61 common days with `significance.py --fresh-stream --common-with <the arms> --pair SPXW a nfsde_capC nsde_capC`; the c = 3 row uses `nfsde`, `nfsde_noanchor`, `nsde_cap3`, `nsde_noanchor_cap3`; the "at bound" column is `median_daily_share_at_bound` of `sigma_saturation.py --names nsde_capC nfsde_capC --every-k-days 8`. SPY: `python run_american_calibrate.py --schedule a --models nsde nsde_noanchor --sigma-max-mag 6 --every-k-days 8 --tag _cap6` |
| Optimisation budget, Table 17 | `significance.py --common-with rb_n200 rh_n200 nfsde_n200 --pair $X nfsde_n200 rh_n200 --pair $X nfsde_n200 rb_n200` (medians `median_A_bps`, `median_B_bps`); the 60-step rows with `--common-with rb rh nfsde` |
| Memory × anchor factorial, Tables 19 and 20 | Table 19: medians of `nsde`, `nfsde`, `nsde_noanchor`, `nfsde_noanchor`; Table 20: `significance.py --fresh-stream --common-with rb rh nsde nfsde nsde_noanchor nfsde_noanchor` with the pairs (`nfsde_noanchor`, `nsde_noanchor`), (`nfsde`, `nsde`), (`nsde`, `nsde_noanchor`), (`nfsde`, `nfsde_noanchor`) |
| Three-seed replicate (Appendix D.6) | `python run_european.py --schedule c --models nfsde nfsde_s1 nfsde_s2 --every-k-days 16 --limit-days 30`: per-seed medians of `final_alpha` and the per-day range over the three seeds |
| Fixed fractional order, Table 22 | `python run_european.py --schedule a --models nfsde_a55 nfsde_a65 nfsde_a75 nfsde_a85 nfsde_a95 --every-k-days 8`, the same with `--schedule c`, and `python run_american_calibrate.py --schedule a` with the same models; median and interquartile range on the days common to these fits and `nfsde` |
| Monte Carlo error of the evaluation, Table 16 | `python rescore.py --symbol SPXW` and `--symbol SPY` (re-scores the stored schedule-(a) fits at 2^13, 2^15, 2^16 and 2^17 paths) |
| LSM sensitivity (Appendix D.2) | `python lsm_sensitivity.py` |
