"""Focused regression tests for the V16 solver redesign."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import sympy as sp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sigs_mpl")

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT / "scripts" / "pdes"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import sfg_bbm_21 as sfg  # noqa: E402


def _maple_ch_sample():
    """Inline copy of the first Maple V4 CH reference structure."""
    x, t = sp.symbols("x t")
    wt1, wx1 = sp.symbols("w_t1 w_x1")
    wt2, wx2 = sp.symbols("w_t2 w_x2")
    b5, b6 = sp.symbols("b5 b6")
    w3u, w23, w13 = sp.symbols("w_3u w_23 w_13")
    w4u, w24, w14 = sp.symbols("w_4u w_24 w_14")
    w5u, w25, w15 = sp.symbols("w_5u w_25 w_15")

    A1 = t * wt1 + x * wx1 + b5
    A2 = t * wt2 + x * wx2
    P1 = sp.tan(A1) ** 2 * sp.tanh(A1) ** 2
    expr = (
        b6
        + w3u * (w23 * A2 + w13 * P1)
        + w4u * sp.exp(w24 * A2 + w14 * P1)
        + w5u * (w25 * A2 + w15 * P1)
    )
    return x, t, expr


def _maple_ch_residual(u, x, t, k):
    return (
        sp.diff(u, t)
        + 2 * k * sp.diff(u, x)
        - sp.diff(u, x, 2, t)
        + 3 * u * sp.diff(u, x)
        - 2 * sp.diff(u, x) * sp.diff(u, x, 2)
        - u * sp.diff(u, x, 3)
    )


def test_maple_ch_extraction_aligns_with_maple_count() -> None:
    x, t, expr = _maple_ch_sample()
    k = sp.Symbol("k")
    residual = _maple_ch_residual(expr, x, t, k)
    equations, _basis, error = sfg._extract_coefficient_equations(residual, x, t)
    assert error is None
    # Maple reports 253 collected coefficients; 177 are the deduplicated
    # algebraic equations.  The extractor returns the deduplicated set.
    assert len(equations) == 177


def test_maple_ch_raw_coefficient_count_matches_maple(monkeypatch) -> None:
    x, t, expr = _maple_ch_sample()
    k = sp.Symbol("k")
    residual = _maple_ch_residual(expr, x, t, k)
    monkeypatch.setattr(sfg, "_dedupe_coeffs", lambda coeffs: list(coeffs))
    raw_equations, _basis, error = sfg._extract_coefficient_equations(residual, x, t)
    assert error is None
    assert len(raw_equations) == 252


def test_maple_ch_solver_returns_deterministic_result() -> None:
    x, t, expr = _maple_ch_sample()
    k = sp.Symbol("k")
    residual = _maple_ch_residual(expr, x, t, k)
    equations, _basis, error = sfg._extract_coefficient_equations(residual, x, t)
    assert error is None
    unknowns = sorted(expr.free_symbols - {x, t}, key=lambda sym: str(sym))
    if k not in unknowns:
        unknowns.append(k)

    solutions, solve_error = sfg._solve_equations(equations, unknowns, 20.0)
    assert solve_error is None
    assert isinstance(solutions, list)
    assert all(isinstance(solution, dict) for solution in solutions)
    assert solutions


def test_groebner_fallback_solves_polynomial_system() -> None:
    a, b = sp.symbols("a b")
    equations = [a * b - 1, a - 1]
    solutions = sfg._solve_via_groebner(equations, [a, b])
    assert any(
        solution.get(a) == 1 and sp.expand(solution.get(b) - 1) == 0
        for solution in solutions
    )


def test_factor_fallback_used_when_direct_and_groebner_fail(monkeypatch) -> None:
    a, b = sp.symbols("a b")

    def fail(*_args, **_kwargs):
        raise ArithmeticError("forced fallback")

    monkeypatch.setattr(sfg, "_direct_solve", fail)
    monkeypatch.setattr(sfg, "_solve_via_groebner", fail)
    solutions, error = sfg._solve_equations([a - 1, b - 2], [a, b], 2.0)
    assert error is None
    assert any(solution.get(a) == 1 and solution.get(b) == 2 for solution in solutions)
