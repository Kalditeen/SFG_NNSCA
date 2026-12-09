"""Degasperis-Procesi equation residual for the symbolic solver."""

from __future__ import annotations

import sympy as sp

from nnsca.models import T, X
from .runtime import PDERuntime


def dp_residual(u: sp.Expr) -> sp.Expr:
    """Return the Degasperis-Procesi residual.

    ``u_t - u_{xxt} + 4*u*u_x - 3*u_x*u_xx - u*u_xxx``
    """
    return (
        sp.diff(u, T)
        - sp.diff(u, T, X, 2)
        + 4 * u * sp.diff(u, X)
        - 3 * sp.diff(u, X) * sp.diff(u, X, 2)
        - u * sp.diff(u, X, 3)
    )


DP_EQUATION = "u_t - u_{xxt} + 4*u*u_x - 3*u_x*u_xx - u*u_xxx = 0"


DP_RUNTIME = PDERuntime(
    name="DP",
    residual=dp_residual,
    equation=DP_EQUATION,
    parameters={},
)
