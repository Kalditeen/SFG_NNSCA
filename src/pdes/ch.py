"""Camassa-Holm equation residual for the symbolic solver."""

from __future__ import annotations

import sympy as sp

from nnsca.models import T, X
from .runtime import PDERuntime


def ch_residual(u: sp.Expr, kappa: sp.Basic = 1) -> sp.Expr:
    """Return the standard Camassa-Holm residual.

    ``u_t + 2*kappa*u_x - u_{xxt} + 3*u*u_x - 2*u_x*u_xx - u*u_xxx``
    """
    return (
        sp.diff(u, T)
        + 2 * kappa * sp.diff(u, X)
        - sp.diff(u, T, X, 2)
        + 3 * u * sp.diff(u, X)
        - 2 * sp.diff(u, X) * sp.diff(u, X, 2)
        - u * sp.diff(u, X, 3)
    )


CH_EQUATION = (
    "u_t + 2*kappa*u_x - u_{xxt} + 3*u*u_x - 2*u_x*u_xx - u*u_xxx = 0"
)


CH_RUNTIME = PDERuntime(
    name="CH",
    residual=ch_residual,
    equation=CH_EQUATION,
    parameters={"kappa": None},
)
