import sympy as sp


def assert_zero(expr, name):
    expanded = sp.expand(expr)
    if expanded != 0:
        simplified = sp.simplify(expanded)
        if simplified != 0:
            raise AssertionError(f"{name} did not reduce to zero:\n{simplified}")
    print(f"PASS {name}", flush=True)


def verify_discrete_adjoint_identities():
    """Verify the adjoint identities as polynomial DAG identities.

    The symbols my/sy/mt/st stand for local Jacobian-vector ingredients:
      my[n] = d mu_n / d Y_n
      sy[n] = d sigma_n / d Y_n
      mt[n] = d mu_n / d theta
      st[n] = d sigma_n / d phi

    This avoids expanding arbitrary function expressions while still checking
    the exact chain-rule/indexing structure of Eqs. 12–19.
    """
    N = 8
    z = sp.symbols(f"z0:{N}")
    bar = sp.symbols(f"bar0:{N + 1}")  # direct partial dL/dY_n
    wm = sp.symbols(f"wm0:{N}")        # drift weights
    ws = sp.symbols(f"ws0:{N}")        # diffusion weights
    dwm = sp.symbols(f"dwm0:{N}")      # d drift weights / d alpha
    dws = sp.symbols(f"dws0:{N}")      # d diffusion weights / d alpha
    my = sp.symbols(f"my0:{N}")
    sy = sp.symbols(f"sy0:{N}")
    mt = sp.symbols(f"mt0:{N}")
    st = sp.symbols(f"st0:{N}")
    mu = sp.symbols(f"mu0:{N}")
    sig = sp.symbols(f"sig0:{N}")

    def edge_y(j, n):
        """Local partial dY_j / dY_n, holding other graph nodes fixed."""
        if n == 0:
            return 1 + wm[j - 1] * my[0] + ws[j - 1] * z[0] * sy[0]
        return wm[j - 1 - n] * my[n] + ws[j - 1 - n] * z[n] * sy[n]

    def edge_theta(j):
        return sum(wm[j - 1 - n] * mt[n] for n in range(j))

    def edge_phi(j):
        return sum(ws[j - 1 - n] * z[n] * st[n] for n in range(j))

    def edge_alpha(j):
        return sum(dwm[j - 1 - n] * mu[n] + dws[j - 1 - n] * sig[n] * z[n] for n in range(j))

    # Direct reverse-mode recurrence from the full solver DAG.
    a_direct = list(bar)
    for n in reversed(range(N)):
        a_direct[n] = bar[n] + sum(a_direct[j] * edge_y(j, n) for j in range(n + 1, N + 1))

    # Accumulator (lambda) recurrence of the paper, Eqs. 14–16.
    a_lambda = list(bar)
    for n in reversed(range(1, N)):
        lambda_mu = sum(wm[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1))
        lambda_sig = sum(ws[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1))
        a_lambda[n] = bar[n] + lambda_mu * my[n] + lambda_sig * z[n] * sy[n]

    lambda_mu0 = sum(wm[j - 1] * a_lambda[j] for j in range(1, N + 1))
    lambda_sig0 = sum(ws[j - 1] * a_lambda[j] for j in range(1, N + 1))
    a_lambda[0] = (
        bar[0]
        + sum(a_lambda[j] for j in range(1, N + 1))
        + lambda_mu0 * my[0]
        + lambda_sig0 * z[0] * sy[0]
    )

    for n in range(N + 1):
        assert_zero(a_direct[n] - a_lambda[n], f"state adjoint a{n}")

    # Parameter-gradient identities: direct graph reverse-mode vs reordered sums.
    gtheta_direct = sum(a_lambda[j] * edge_theta(j) for j in range(1, N + 1))
    gtheta_lambda = sum(
        sum(wm[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1)) * mt[n]
        for n in range(N)
    )
    assert_zero(gtheta_direct - gtheta_lambda, "theta gradient")

    gphi_direct = sum(a_lambda[j] * edge_phi(j) for j in range(1, N + 1))
    gphi_lambda = sum(
        sum(ws[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1)) * z[n] * st[n]
        for n in range(N)
    )
    assert_zero(gphi_direct - gphi_lambda, "phi gradient")

    galpha_direct = sum(a_lambda[j] * edge_alpha(j) for j in range(1, N + 1))
    galpha_lambda = sum(
        sum(dwm[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1)) * mu[n]
        + sum(dws[j - 1 - n] * a_lambda[j] for j in range(n + 1, N + 1)) * sig[n] * z[n]
        for n in range(N)
    )
    assert_zero(galpha_direct - galpha_lambda, "alpha gradient rearrangement")


def verify_weight_derivatives():
    """Verify Eq. 20, Eq. 21, and d alpha / d u_alpha."""
    h, alpha, u = sp.symbols("h alpha u", positive=True)

    for i in range(4):
        wmu = h**alpha / sp.gamma(alpha + 1) * ((i + 1) ** alpha - i**alpha)
        expected_mu = (sp.log(h) - sp.digamma(alpha + 1)) * wmu
        if i == 0:
            # lim_{x -> 0+} x^alpha log(x) = 0 for alpha > 0.
            extra_mu = 0
        else:
            extra_mu = h**alpha / sp.gamma(alpha + 1) * (
                (i + 1) ** alpha * sp.log(i + 1) - i**alpha * sp.log(i)
            )
        assert_zero(sp.diff(wmu, alpha) - (expected_mu + extra_mu), f"dw_mu[{i}]/dalpha")

        wsig = h ** (alpha - sp.Rational(1, 2)) / sp.gamma(alpha) * (i + 1) ** (alpha - 1)
        expected_sig = (sp.log(h) + sp.log(i + 1) - sp.digamma(alpha)) * wsig
        assert_zero(sp.diff(wsig, alpha) - expected_sig, f"dw_sigma[{i}]/dalpha")

    sigmoid = 1 / (1 + sp.exp(-u))
    alpha_of_u = sp.Rational(1, 2) + sp.Rational(1, 2) * sigmoid
    assert_zero(
        sp.diff(alpha_of_u, u) - (2 * alpha_of_u - 1) * (1 - alpha_of_u),
        "dalpha/du_alpha",
    )


if __name__ == "__main__":
    verify_discrete_adjoint_identities()
    verify_weight_derivatives()
    print("ALL SYMPY CHECKS PASSED", flush=True)
