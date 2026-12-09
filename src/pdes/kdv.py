"""Korteweg-de Vries equation residual for the symbolic solver."""

from __future__ import annotations

import sympy as sp

from nnsca.models import T, X
from .runtime import PDERuntime


def kdv_residual(
    u: sp.Expr,
    alpha: sp.Basic = 6,
    beta: sp.Basic = 1,
) -> sp.Expr:
    """Return ``u_t + alpha*u*u_x + beta*u_xxx``.

    The defaults match the standard KdV form ``u_t + 6*u*u_x + u_xxx = 0``.
    """
    return (
        sp.diff(u, T)
        + alpha * u * sp.diff(u, X)
        + beta * sp.diff(u, X, 3)
    )


KDV_EQUATION = "u_t + 6*u*u_x + u_xxx = 0"


KDV_RUNTIME = PDERuntime(
    name="KdV",
    residual=kdv_residual,
    equation=KDV_EQUATION,
    parameters={"alpha": 6, "beta": 1},
)
