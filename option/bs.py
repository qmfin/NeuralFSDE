# Adapted from GBS (https://github.com/dedwards25/Python_Option_Pricing), Copyright (c) 2017 Davis W. Edwards, MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
# CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
# IN THE SOFTWARE.
"""
Black-Scholes and Bjerksund-Stensland 2002 option prices and implied-volatility inversion (Section 4.3).

European options (SPXW) are inverted with the Black-Scholes formula on the forward (newton_iv). American options
(SPY) are inverted with the closed-form Bjerksund-Stensland (2002) approximation (newton_iv_bs2002), given the spot
S_0 and the carry b = r - q of the day's fitted forward curve. All functions vectorise over arrays of one shape;
failed inversions return NaN.
"""

from __future__ import annotations

import numpy as np

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _norm_cdf(x):
    # Abramowitz-Stegun 7.1.26, ~1.5e-7 max error.
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    x = np.asarray(x, dtype=np.float64)
    z = x / np.sqrt(2.0)
    sign = np.sign(z)
    az = np.abs(z)
    t = 1.0 / (1.0 + p * az)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-az * az)
    erf_val = sign * y
    return 0.5 * (1.0 + erf_val)


def _norm_pdf(x):
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _d1d2(F, K, T, sigma):
    sT = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sT * sT) / np.maximum(sT, 1e-12)
    d2 = d1 - sT
    return d1, d2


def bs_forward_price(F, K, T, sigma, is_call):
    """Undiscounted forward price of a European option."""
    d1, d2 = _d1d2(F, K, T, sigma)
    call = F * _norm_cdf(d1) - K * _norm_cdf(d2)
    put = K * _norm_cdf(-d2) - F * _norm_cdf(-d1)
    return np.where(is_call, call, put)


def bs_price(F, K, T, sigma, r, is_call):
    """Spot-quoted price (with discount factor)."""
    return np.exp(-r * T) * bs_forward_price(F, K, T, sigma, is_call)


def bs_vega(F, K, T, sigma, r):
    """dPrice/dSigma in spot terms. Same for calls and puts."""
    d1, _ = _d1d2(F, K, T, sigma)
    return np.exp(-r * T) * F * np.sqrt(T) * _norm_pdf(d1)


def newton_iv(market_price, F, K, T, r, is_call,
              *, sigma0: float = 0.20, max_iter: int = 64, tol: float = 1e-7,
              sigma_min: float = 1e-3, sigma_max: float = 5.0) -> np.ndarray:
    """Black-Scholes implied volatility by Newton-Raphson with a bisection fallback. Entries whose price at the
    final volatility misses market_price by more than 1e-3 return NaN."""
    market_price = np.asarray(market_price, dtype=np.float64)
    F = np.broadcast_to(np.asarray(F, dtype=np.float64), market_price.shape)
    K = np.broadcast_to(np.asarray(K, dtype=np.float64), market_price.shape)
    T = np.broadcast_to(np.asarray(T, dtype=np.float64), market_price.shape)
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), market_price.shape)
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), market_price.shape)

    sigma = np.full_like(market_price, sigma0)
    lo = np.full_like(market_price, sigma_min)
    hi = np.full_like(market_price, sigma_max)

    for _ in range(max_iter):
        p = bs_price(F, K, T, sigma, r, is_call)
        diff = p - market_price
        if np.all(np.abs(diff) < tol):
            break
        v = bs_vega(F, K, T, sigma, r)
        # Newton step where vega is large enough; otherwise bisection
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(v > 1e-8, diff / v, 0.0)
        new_sigma = sigma - step
        # Bracket-shrink on bracketed search where Newton steps out of range
        outside = (new_sigma <= lo) | (new_sigma >= hi) | ~np.isfinite(new_sigma)
        # On outside steps fall back to bisection on (lo, hi) using the sign of diff
        mid = 0.5 * (lo + hi)
        new_sigma = np.where(outside, mid, new_sigma)
        # Update brackets
        lo = np.where(diff < 0, np.maximum(lo, sigma), lo)
        hi = np.where(diff > 0, np.minimum(hi, sigma), hi)
        sigma = new_sigma

    final_p = bs_price(F, K, T, sigma, r, is_call)
    bad = np.abs(final_p - market_price) > 1e-3
    sigma = np.where(bad, np.nan, sigma)
    return sigma


# ----------------------------------------------------------------------------
# Bjerksund-Stensland 2002 American option value (Bjerksund & Stensland, "Closed Form Valuation of American
# Options", 2002), vectorised.
#
# Arguments:
#   fs  : spot of the underlying
#   x   : strike
#   t   : time to maturity (years)
#   r   : risk-free rate
#   b   : cost of carry (b = r - q for an asset paying a continuous dividend yield q)
#   v   : volatility
#
# When b >= r the call has no early-exercise premium (Bjerksund-Stensland 2002, Section 2, footnote 2) and its
# American value equals the generalised Black-Scholes value. Puts follow from the McDonald-Schroder (1998)
# put-call symmetry, eq. 19:  P(S, K, T, r, b, sigma) = C_BS2002(K, S, T, r - b, -b, sigma).
# ----------------------------------------------------------------------------


def _gbs_call(fs, x, t, r, b, v):
    """Generalised Black-Scholes European call with cost of carry b. Vectorised."""
    sqrt_t = np.sqrt(t)
    d1 = (np.log(fs / x) + (b + 0.5 * v * v) * t) / (v * sqrt_t)
    d2 = d1 - v * sqrt_t
    return fs * np.exp((b - r) * t) * _norm_cdf(d1) - x * np.exp(-r * t) * _norm_cdf(d2)


# Gauss-Legendre nodes and weights of the Genz bivariate normal algorithm: 6 points for 0.3 <= |rho| < 0.75 and
# 10 points for 0.75 <= |rho| < 0.925. Bjerksund-Stensland 2002 evaluates it at rho = +-sqrt(t1 / t2), about
# +-0.786, where the 10-point rule applies.
_GENZ_W6 = np.array([
    0.04717533638651177, 0.1069393259953183, 0.1600783285433464,
    0.2031674267230659, 0.2334925365383547, 0.2491470458134029,
])
_GENZ_X6 = np.array([
    0.9815606342467191, 0.904117256370475, 0.769902674194305,
    0.5873179542866171, 0.3678314989981802, 0.1252334085114692,
])
_GENZ_W10 = np.array([
    0.01761400713915212, 0.04060142980038694, 0.06267204833410905,
    0.08327674157670475, 0.1019301198172404, 0.1181945319615184,
    0.1316886384491766, 0.1420961093183821, 0.1491729864726037,
    0.1527533871307259,
])
_GENZ_X10 = np.array([
    0.9931285991850949, 0.9639719272779138, 0.9122344282513259,
    0.8391169718222188, 0.7463319064601508, 0.6360536807265150,
    0.5108670019508271, 0.3737060887154196, 0.2277858511416451,
    0.07652652113349733,
])


def _cbnd_vec(a, b, rho):
    """Genz bivariate normal distribution P(X <= a, Y <= b; corr = rho) for arrays a, b of one shape and a scalar
    |rho| < 0.925 (the range Bjerksund-Stensland 2002 needs)."""
    if not (np.isfinite(rho) and abs(rho) < 0.925):
        raise ValueError(f"rho must satisfy |rho| < 0.925, got {rho}")

    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # Genz convention: dh = -a, dk = -b
    h = -a
    k = -b

    if rho == 0:
        out = _norm_cdf(-h) * _norm_cdf(-k)
    else:
        tp = 2 * np.pi
        hk = h * k
        # Pick weights/nodes by |rho|
        if abs(rho) < 0.3:
            w_base = np.array([0.1713244923791705, 0.3607615730481384, 0.4679139345726904])
            x_base = np.array([0.9324695142031522, 0.6612093864662647, 0.238619186083197])
        elif abs(rho) < 0.75:
            w_base = _GENZ_W6
            x_base = _GENZ_X6
        else:
            w_base = _GENZ_W10
            x_base = _GENZ_X10
        w = np.concatenate((w_base, w_base))
        x = np.concatenate((1 - x_base, 1 + x_base))

        hs = (h * h + k * k) / 2.0
        asr = np.arcsin(rho) / 2.0
        sn = np.sin(asr * x)  # (n_quad,)
        # exp((sn hk - hs) / (1 - sn^2)) with shape a.shape + (n_quad,)
        ratio = (sn[None, ...] * hk[..., None] - hs[..., None]) / (1.0 - sn[None, ...] ** 2)
        # Avoid overflow (clip)
        ratio = np.clip(ratio, -700, 700)
        bvn = np.sum(np.exp(ratio) * w[None, ...], axis=-1)
        bvn = bvn * asr / tp + _norm_cdf(-h) * _norm_cdf(-k)
        out = bvn

    # Apply infinity boundary conditions
    # If a == inf or b == inf: 0
    # If a == -inf: norm_cdf(-b) if b != -inf else 1
    # If b == -inf (and a != -inf): norm_cdf(-a)
    out = np.where(np.broadcast_to((h == np.inf) | (k == np.inf), out.shape), 0.0, out)
    out = np.where(np.broadcast_to((h == -np.inf) & (k == -np.inf), out.shape), 1.0, out)
    # a==-inf, b finite
    mask_a_neg = (h == -np.inf) & np.isfinite(k)
    if np.any(mask_a_neg):
        out = np.where(mask_a_neg, _norm_cdf(-k), out)
    mask_b_neg = (k == -np.inf) & np.isfinite(h)
    if np.any(mask_b_neg):
        out = np.where(mask_b_neg, _norm_cdf(-h), out)
    # Clip to [0, 1]
    return np.clip(out, 0.0, 1.0)


def _phi(fs, t, gamma, h, i, r, b, v):
    """The phi function from Bjerksund-Stensland 2002. Vectorised."""
    fs = np.asarray(fs, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    sqrt_t = np.sqrt(t)
    d1 = -(np.log(fs / h) + (b + (gamma - 0.5) * v * v) * t) / (v * sqrt_t)
    d2 = d1 - 2.0 * np.log(i / fs) / (v * sqrt_t)
    lambda1 = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * v * v
    kappa = (2.0 * b) / (v * v) + (2.0 * gamma - 1.0)
    return np.exp(lambda1 * t) * (fs ** gamma) * (
        _norm_cdf(d1) - ((i / fs) ** kappa) * _norm_cdf(d2)
    )


def _psi(fs, t2, gamma, h, i2, i1, t1, r, b, v):
    """The psi function from Bjerksund-Stensland 2002. Vectorised."""
    fs = np.asarray(fs, dtype=np.float64)
    t1 = np.asarray(t1, dtype=np.float64)
    t2 = np.asarray(t2, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    i1 = np.asarray(i1, dtype=np.float64)
    i2 = np.asarray(i2, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)

    vsqrt_t1 = v * np.sqrt(t1)
    vsqrt_t2 = v * np.sqrt(t2)
    bgamma_t1 = (b + (gamma - 0.5) * v * v) * t1
    bgamma_t2 = (b + (gamma - 0.5) * v * v) * t2

    d1 = (np.log(fs / i1) + bgamma_t1) / vsqrt_t1
    d3 = (np.log(fs / i1) - bgamma_t1) / vsqrt_t1
    d2 = (np.log((i2 ** 2) / (fs * i1)) + bgamma_t1) / vsqrt_t1
    d4 = (np.log((i2 ** 2) / (fs * i1)) - bgamma_t1) / vsqrt_t1

    e1 = (np.log(fs / h) + bgamma_t2) / vsqrt_t2
    e2 = (np.log((i2 ** 2) / (fs * h)) + bgamma_t2) / vsqrt_t2
    e3 = (np.log((i1 ** 2) / (fs * h)) + bgamma_t2) / vsqrt_t2
    e4 = (np.log((fs * (i1 ** 2)) / (h * (i2 ** 2))) + bgamma_t2) / vsqrt_t2

    # Correlation sqrt(t1 / t2), the same for every entry since t1 / t2 is a constant
    tau_arr = np.sqrt(t1 / t2)
    tau_scalar = float(tau_arr.flat[0]) if tau_arr.size else float(tau_arr)

    lambda1 = -r + gamma * b + 0.5 * gamma * (gamma - 1.0) * v * v
    kappa = (2.0 * b) / (v * v) + (2.0 * gamma - 1.0)

    psi_val = np.exp(lambda1 * t2) * (fs ** gamma) * (
        _cbnd_vec(-d1, -e1, tau_scalar)
        - ((i2 / fs) ** kappa) * _cbnd_vec(-d2, -e2, tau_scalar)
        - ((i1 / fs) ** kappa) * _cbnd_vec(-d3, -e3, -tau_scalar)
        + ((i1 / i2) ** kappa) * _cbnd_vec(-d4, -e4, -tau_scalar)
    )
    return psi_val


def _bjerksund_stensland_2002_call(fs, x, t, r, b, v):
    """Bjerksund-Stensland 2002 American call value (vectorised); puts go through _bs2002_price.

    When b >= r early exercise is never optimal and the value is the generalised Black-Scholes value
    (Bjerksund-Stensland 2002, footnote 2). When fs >= i2 immediate exercise is optimal and the value is fs - x.
    The value is floored at the European value, which the two-step approximation can undershoot near the boundary.
    """
    fs = np.asarray(fs, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    # During the inversion sigma can pass through very small values, where beta = O(1/v^2) and fs^beta
    # overflows; the search leaves that region, so the volatility is floored at 1e-3 and overflow is ignored.
    v = np.asarray(v, dtype=np.float64)
    v = np.maximum(v, 1e-3)

    fs_b, x_b, t_b, r_b, b_b, v_b = np.broadcast_arrays(fs, x, t, r, b, v)
    european = _gbs_call(fs_b, x_b, t_b, r_b, b_b, v_b)

    # Power terms such as fs^beta can overflow at small volatilities; non-finite values fall back to the
    # European value below.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _bs2002_call_inner(fs_b, x_b, t_b, r_b, b_b, v_b, european)


def _bs2002_call_inner(fs_b, x_b, t_b, r_b, b_b, v_b, european):
    v2 = v_b * v_b
    t1 = 0.5 * (np.sqrt(5.0) - 1.0) * t_b
    t2 = t_b

    beta_inside = ((b_b / v2 - 0.5) ** 2) + 2.0 * r_b / v2
    beta_inside = np.abs(beta_inside)  # numerical safety
    beta = (0.5 - b_b / v2) + np.sqrt(beta_inside)
    # avoid divide-by-zero when beta == 1 (b -> r limit); clip to >1 + eps
    beta_safe = np.where(np.abs(beta - 1.0) < 1e-10, 1.0 + 1e-10, beta)
    b_infinity = (beta_safe / (beta_safe - 1.0)) * x_b
    rmb = r_b - b_b
    # B_0 = max{K, (r / (r - b)) K} (Bjerksund-Stensland 2002, eq. 13) when r > b
    b_zero = np.where(
        rmb > 1e-10,
        np.maximum(x_b, (r_b / rmb) * x_b),
        x_b,  # r <= b: the generalised Black-Scholes value is used below
    )
    denom = (b_infinity - b_zero) * b_zero
    safe_denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)

    h1 = -(b_b * t1 + 2.0 * v_b * np.sqrt(t1)) * (x_b * x_b / safe_denom)
    h2 = -(b_b * t2 + 2.0 * v_b * np.sqrt(t2)) * (x_b * x_b / safe_denom)
    i1 = b_zero + (b_infinity - b_zero) * (1.0 - np.exp(h1))
    i2 = b_zero + (b_infinity - b_zero) * (1.0 - np.exp(h2))

    # alpha = (i - x) * i^(-beta); guard i>0
    i1_safe = np.maximum(i1, 1e-10)
    i2_safe = np.maximum(i2, 1e-10)
    alpha1 = (i1 - x_b) * (i1_safe ** (-beta_safe))
    alpha2 = (i2 - x_b) * (i2_safe ** (-beta_safe))

    # Bjerksund-Stensland 2002 value
    # value = alpha2 * fs^beta
    #       - alpha2 * phi(fs, t1, beta, i2, i2)
    #       + phi(fs, t1, 1, i2, i2) - phi(fs, t1, 1, i1, i2)
    #       - x * phi(fs, t1, 0, i2, i2) + x * phi(fs, t1, 0, i1, i2)
    #       + alpha1 * phi(fs, t1, beta, i1, i2)
    #       - alpha1 * psi(fs, t2, beta, i1, i2, i1, t1)
    #       + psi(fs, t2, 1, i1, i2, i1, t1) - psi(fs, t2, 1, x, i2, i1, t1)
    #       - x * psi(fs, t2, 0, i1, i2, i1, t1) + x * psi(fs, t2, 0, x, i2, i1, t1)
    fs_pow_beta = fs_b ** beta_safe

    val = (
        alpha2 * fs_pow_beta
        - alpha2 * _phi(fs_b, t1, beta_safe, i2, i2, r_b, b_b, v_b)
        + _phi(fs_b, t1, 1.0, i2, i2, r_b, b_b, v_b)
        - _phi(fs_b, t1, 1.0, i1, i2, r_b, b_b, v_b)
        - x_b * _phi(fs_b, t1, 0.0, i2, i2, r_b, b_b, v_b)
        + x_b * _phi(fs_b, t1, 0.0, i1, i2, r_b, b_b, v_b)
        + alpha1 * _phi(fs_b, t1, beta_safe, i1, i2, r_b, b_b, v_b)
        - alpha1 * _psi(fs_b, t2, beta_safe, i1, i2, i1, t1, r_b, b_b, v_b)
        + _psi(fs_b, t2, 1.0, i1, i2, i1, t1, r_b, b_b, v_b)
        - _psi(fs_b, t2, 1.0, x_b, i2, i1, t1, r_b, b_b, v_b)
        - x_b * _psi(fs_b, t2, 0.0, i1, i2, i1, t1, r_b, b_b, v_b)
        + x_b * _psi(fs_b, t2, 0.0, x_b, i2, i1, t1, r_b, b_b, v_b)
    )

    # Immediate exercise: fs >= i2 => return fs - x
    immediate = np.maximum(fs_b - x_b, 0.0)
    val = np.where(fs_b >= i2, immediate, val)

    # If overflow produced NaN/inf, fall back to European
    val = np.where(np.isfinite(val), val, european)

    # Floor by European value (boundary breakdown)
    val = np.maximum(val, european)

    # If b >= r: no early-exercise premium, fall through to European
    val = np.where(b_b >= r_b, european, val)

    return val


def _bs2002_price(fs, x, t, r, b, v, is_call):
    """Bjerksund-Stensland 2002 American price; puts by the put-call symmetry
    P(S, K, T, r, b, sigma) = C_BS2002(K, S, T, r - b, -b, sigma). Vectorised over arrays of one shape."""
    fs = np.asarray(fs, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    is_call = np.asarray(is_call, dtype=bool)

    fs_b, x_b, t_b, r_b, b_b, v_b, ic_b = np.broadcast_arrays(fs, x, t, r, b, v, is_call)

    # Compute call and put values
    call_val = _bjerksund_stensland_2002_call(fs_b, x_b, t_b, r_b, b_b, v_b)
    # Put: swap fs<->x, r->r-b, b->-b, sigma unchanged
    put_val = _bjerksund_stensland_2002_call(x_b, fs_b, t_b, r_b - b_b, -b_b, v_b)

    return np.where(ic_b, call_val, put_val)


def newton_iv_bs2002(market_price, fs, x, t, r, b, is_call,
                     *, sigma0: float = 0.20, max_iter: int = 64,
                     tol: float = 1e-7,
                     sigma_min: float = 1e-3, sigma_max: float = 5.0) -> np.ndarray:
    """Bjerksund-Stensland 2002 implied volatility of American prices by Newton-Raphson with a bisection fallback.

    The Newton step uses the Black-Scholes vega on the forward fs exp(b t) in place of the American vega; a
    bisection bracket takes over when a step leaves it. Entries whose price at the final volatility misses
    market_price by more than 1e-3 return NaN. Arguments (broadcast to one shape): fs the spot (S_0 of
    pricer_lsm.fit_forward_curve), x the strike, t the maturity in years, r the risk-free rate, b the carry r - q
    and is_call.
    """
    market_price = np.asarray(market_price, dtype=np.float64)
    fs = np.broadcast_to(np.asarray(fs, dtype=np.float64), market_price.shape)
    x = np.broadcast_to(np.asarray(x, dtype=np.float64), market_price.shape)
    t = np.broadcast_to(np.asarray(t, dtype=np.float64), market_price.shape)
    r = np.broadcast_to(np.asarray(r, dtype=np.float64), market_price.shape)
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), market_price.shape)
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), market_price.shape)

    sigma = np.full_like(market_price, sigma0)
    lo = np.full_like(market_price, sigma_min)
    hi = np.full_like(market_price, sigma_max)

    # Black-Scholes vega on the forward fs exp(b t) as the Newton derivative
    F_proxy = fs * np.exp(b * t)
    for _ in range(max_iter):
        p = _bs2002_price(fs, x, t, r, b, sigma, is_call)
        diff = p - market_price
        if np.all(np.abs(diff) < tol):
            break
        v_proxy = bs_vega(F_proxy, x, t, sigma, r)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(v_proxy > 1e-8, diff / v_proxy, 0.0)
        new_sigma = sigma - step
        outside = (new_sigma <= lo) | (new_sigma >= hi) | ~np.isfinite(new_sigma)
        mid = 0.5 * (lo + hi)
        new_sigma = np.where(outside, mid, new_sigma)
        # Update brackets based on monotonicity (price increases in sigma)
        lo = np.where(diff < 0, np.maximum(lo, sigma), lo)
        hi = np.where(diff > 0, np.minimum(hi, sigma), hi)
        sigma = new_sigma

    final_p = _bs2002_price(fs, x, t, r, b, sigma, is_call)
    bad = np.abs(final_p - market_price) > 1e-3
    sigma = np.where(bad, np.nan, sigma)
    return sigma
