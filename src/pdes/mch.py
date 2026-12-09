"""Modified Camassa-Holm equation residual for the symbolic solver."""

from __future__ import annotations

import sympy as sp

from nnsca.models import T, X
from .runtime import PDERuntime


def mch_residual(u: sp.Expr, kappa: sp.Basic = 1) -> sp.Expr:
    """Return the modified Camassa-Holm residual.

    ``u_t - u_{xxt} + 2*kappa*u_x + 3*u**2*u_x - 2*u_x*u_xx - u*u_xxx``
    """
    return (
        sp.diff(u, T)
        - sp.diff(u, T, X, 2)
        + 2 * kappa * sp.diff(u, X)
        + 3 * u**2 * sp.diff(u, X)
        - 2 * sp.diff(u, X) * sp.diff(u, X, 2)
        - u * sp.diff(u, X, 3)
    )


MCH_EQUATION = (
    "u_t - u_{xxt} + 2*kappa*u_x + 3*u**2*u_x - 2*u_x*u_xx - u*u_xxx = 0"
)


MCH_RUNTIME = PDERuntime(
    name="mCH",
    residual=mch_residual,
    equation=MCH_EQUATION,
    parameters={"kappa": None},
)
