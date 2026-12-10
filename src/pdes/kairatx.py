"""Kairat-X equation residual for the symbolic solver."""

from __future__ import annotations

import sympy as sp

from nnsca.models import T, X
from .runtime import PDERuntime


def kairatx_residual(u: sp.Expr) -> sp.Expr:
    """Return the Kairat-X residual.

    ``q_tt + q_xxxt - 3*(q_x*q_t)_x``
    """
    return (
        sp.diff(u, T, 2)
        + sp.diff(u, T, X, 3)
        - 3 * sp.diff(sp.diff(u, X) * sp.diff(u, T), X)
    )


KAIRATX_EQUATION = "q_tt + q_xxxt - 3*(q_x*q_t)_x = 0"


KAIRATX_RUNTIME = PDERuntime(
    name="Kairat-X",
    residual=kairatx_residual,
    equation=KAIRATX_EQUATION,
    parameters={},
)
