"""
Shared core for the Neural FSDE library.

Contains:
    - FSDEAdjoint     : torch.autograd.Function implementing the adjoint
                        method derived in the paper.
    - adjoint_solve   : convenience wrapper around FSDEAdjoint.apply that
                        gathers parameters from the drift and diffusion
                        networks.
    - Net             : standard 3-layer MLP head (time-dependent: takes
                        (t, x) and concatenates t).
    - TimeInvNet      : 3-layer MLP head that ignores the time argument
                        (takes (t, x) but returns f(x) only).
    - alpha_to_u, u_to_alpha : the (1/2, 1] sigmoid parametrisation
                                α = 1/2 + (1/2)·sigmoid(u_α).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.autograd import Function


# =============================================================================
# Adjoint method (Section 3.3 of the paper).
# =============================================================================
class FSDEAdjoint(Function):
    """Differentiable Caputo Neural FSDE solver.

    Forward pass uses the Euler-Maruyama scheme (Eqs. 8–10 of the paper);
    backward pass computes gradients with respect to x0, the unnormalised α,
    and the drift / diffusion network parameters via the discrete adjoint
    (Eqs. 12–21). Only the trajectory Y and the noise Z are kept for the
    backward pass, O(N · D · B) memory; the drift and diffusion are re-evaluated
    there, and the autograd graph of the solver is not retained.

    α is parametrised as α = 0.5 + 0.5·sigmoid(unnormalised_alpha) so that it
    stays in the well-posed range (1/2, 1] (see Section 3.1).
    """

    @staticmethod
    def forward(ctx, mu_net, sigma_net, t, h, x0, Z, unnormalized_alpha, *params):
        B, D = x0.shape
        device = x0.device
        N = Z.shape[1]

        ctx.mu_net = mu_net
        ctx.sigma_net = sigma_net
        ctx.N = N
        ctx.t = t
        ctx.unnormalized_alpha = unnormalized_alpha
        ctx.h = h

        # alpha is constrained to (1/2, 1] for well-posedness
        alpha = 0.5 + 0.5 * torch.sigmoid(unnormalized_alpha)
        gamma_alpha = torch.lgamma(alpha).exp()
        gamma_alpha_plus1 = torch.lgamma(alpha + 1).exp()

        i = torch.arange(N, dtype=torch.float32, device=device)

        weights_drift = (h ** alpha) * ((i + 1) ** alpha - i ** alpha) / gamma_alpha_plus1
        weights_diffusion = (
            (h ** (alpha - 0.5)) * ((i + 1) ** (alpha - 1)) / gamma_alpha
        )

        Y = torch.zeros(B, N + 1, D, device=device)
        Y[:, 0, :] = x0

        # Drift and diffusion evaluations of the history sums; used only during
        # the forward pass (the backward pass re-evaluates them from Y).
        mu_cache = torch.zeros(B, N, D, device=device)
        sigma_cache = torch.zeros(B, N, D, device=device)

        for j in range(N):
            mu_cache[:, j, :] = mu_net(t[j], Y[:, j, :])
            sigma_cache[:, j, :] = sigma_net(t[j], Y[:, j, :]) * Z[:, j, :]

            drift_sum = torch.sum(
                weights_drift[: j + 1].flip(dims=[0]).view(1, -1, 1)
                * mu_cache[:, : j + 1, :],
                dim=1,
            )
            diffusion_sum = torch.sum(
                weights_diffusion[: j + 1].flip(dims=[0]).view(1, -1, 1)
                * sigma_cache[:, : j + 1, :],
                dim=1,
            )
            Y[:, j + 1, :] = x0 + drift_sum + diffusion_sum

        ctx.save_for_backward(Y, Z, weights_drift, weights_diffusion)
        return Y

    @staticmethod
    def backward(ctx, grad_output):
        Y, Z, weights_drift, weights_diffusion = ctx.saved_tensors
        mu_net, sigma_net = ctx.mu_net, ctx.sigma_net
        N, t = ctx.N, ctx.t
        unnormalized_alpha, h = ctx.unnormalized_alpha, ctx.h

        mu_params = tuple(mu_net.parameters())
        sigma_params = tuple(sigma_net.parameters())

        a = grad_output.clone()

        grad_mu_params = [torch.zeros_like(p) for p in mu_params]
        grad_sigma_params = [torch.zeros_like(p) for p in sigma_params]

        alpha = 0.5 + 0.5 * torch.sigmoid(unnormalized_alpha)
        gamma_alpha_plus1 = torch.lgamma(alpha + 1).exp()
        i = torch.arange(N, dtype=torch.float32, device=Y.device)
        psi_alpha = torch.digamma(alpha)
        psi_alpha_plus1 = torch.digamma(alpha + 1)

        term1_mu = (torch.log(h) - psi_alpha_plus1) * weights_drift
        term2_mu = (h ** alpha / gamma_alpha_plus1) * (
            (i + 1) ** alpha * torch.log(i + 1) - i ** alpha * torch.log(i)
        )
        term2_mu[0] = 0  # 0 * log(0) -> 0 in the limit

        dw_dalpha_mu = term1_mu + term2_mu
        dw_dalpha_sigma = (
            torch.log(h) + torch.log(i + 1) - psi_alpha
        ) * weights_diffusion

        grad_L_alpha = torch.tensor(0.0, device=Y.device)

        for n in range(N - 1, -1, -1):
            Y_n = Y[:, n, :].clone().detach().requires_grad_(True)
            a_future = a[:, n + 1 :, :]

            lambda_mu_n = torch.sum(
                a_future * weights_drift[: N - n].view(1, -1, 1), dim=1
            )
            lambda_sigma_n = torch.sum(
                a_future * weights_diffusion[: N - n].view(1, -1, 1), dim=1
            )

            grad_output_sigma = lambda_sigma_n * Z[:, n, :]

            with torch.enable_grad():
                mu_n = mu_net(t[n], Y_n)
                vjp_m_x, *vjp_mu_params = torch.autograd.grad(
                    outputs=mu_n,
                    inputs=[Y_n] + list(mu_params),
                    grad_outputs=lambda_mu_n,
                    allow_unused=True,
                    retain_graph=True,
                )
                sigma_n = sigma_net(t[n], Y_n)
                vjp_s_x, *vjp_sigma_params = torch.autograd.grad(
                    outputs=sigma_n,
                    inputs=[Y_n] + list(sigma_params),
                    grad_outputs=grad_output_sigma,
                    allow_unused=True,
                )

            for i_p, p in enumerate(vjp_mu_params):
                if p is not None:
                    grad_mu_params[i_p] += p
            for i_p, p in enumerate(vjp_sigma_params):
                if p is not None:
                    grad_sigma_params[i_p] += p

            if vjp_m_x is not None:
                a[:, n, :] += vjp_m_x
            if vjp_s_x is not None:
                a[:, n, :] += vjp_s_x

            grad_L_alpha += torch.sum(
                mu_n.detach()
                * torch.sum(a_future * dw_dalpha_mu[: N - n].view(1, -1, 1), dim=1)
            ) + torch.sum(
                sigma_n.detach() * Z[:, n, :]
                * torch.sum(a_future * dw_dalpha_sigma[: N - n].view(1, -1, 1), dim=1)
            )

        # d alpha / d u_alpha = (2*alpha - 1) * (1 - alpha) for the (1/2, 1]
        # parametrisation alpha = 0.5 + 0.5*sigmoid(u_alpha)
        grad_unnormalized_alpha = grad_L_alpha * (2 * alpha - 1) * (1 - alpha)

        a[:, 0, :] = a[:, 0, :] + a[:, 1:, :].sum(dim=1)
        grad_x0 = a[:, 0, :]
        final_param_grads = grad_mu_params + grad_sigma_params

        return (
            None, None, None, None,
            grad_x0,
            None,
            grad_unnormalized_alpha,
            *final_param_grads,
        )


def adjoint_solve(mu_net, sigma_net, t, h, x0, Z, unnormalized_alpha):
    """Convenience wrapper: gathers parameters and applies FSDEAdjoint."""
    all_params = tuple(mu_net.parameters()) + tuple(sigma_net.parameters())
    return FSDEAdjoint.apply(mu_net, sigma_net, t, h, x0, Z, unnormalized_alpha,
                             *all_params)


# =============================================================================
# Network heads.
# =============================================================================
class Net(nn.Module):
    """3-layer tanh MLP that takes (t_scalar, x) and concatenates t with x.

    Use this when the dynamics may be explicitly time-dependent.
    """

    def __init__(self, in_dim: int, hid: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, t_scalar, x):
        if t_scalar.dim() == 0:
            t_exp = t_scalar.expand(x.shape[0], 1)
        else:
            t_exp = t_scalar.view(1, 1).expand(x.shape[0], 1)
        return self.net(torch.cat([t_exp, x], dim=1))


class TimeInvNet(nn.Module):
    """3-layer tanh MLP that ignores the time argument (returns f(x) only).

    Useful when the truth is autonomous (the toy example) so that the model
    can't absorb a wrong α via spurious time-dependence.
    """

    def __init__(self, in_dim: int, hid: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.Tanh(),
            nn.Linear(hid, out_dim),
        )

    def forward(self, t, x):
        return self.net(x)


# =============================================================================
# α parametrisation: α = 0.5 + 0.5·sigmoid(u) maps the real line onto (1/2, 1),
# inside the well-posed range (1/2, 1] of Section 3.1 (α = 1 is the limit u → ∞).
# =============================================================================
def alpha_to_u(alpha: float) -> float:
    """Inverse of α = 0.5 + 0.5·sigmoid(u). Requires 1/2 < α < 1."""
    s = 2.0 * alpha - 1.0
    return math.log(s / (1.0 - s))


def u_to_alpha(u: torch.Tensor) -> torch.Tensor:
    """Forward map u → α."""
    return 0.5 + 0.5 * torch.sigmoid(u)
