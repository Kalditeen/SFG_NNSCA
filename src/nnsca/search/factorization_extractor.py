"""Deterministic executor for LLM-planned residual factorization.

The LLM proposes only identity rewrites and an optional global common factor.
Atom discovery and coefficient extraction are delegated to the existing
``sfg._extract_coefficient_equations`` helper, which replaces bottom-level
functions with fresh symbols and calls ``Poly.coeffs``.  That helper already
handles nested compositions such as ``exp(JacobiCN(...))``.

The LLM never supplies atom definitions and never performs algebra.  A plan
is rejected unless every rule id is known and any proposed common factor
divides the rewritten residual exactly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
PDES_DIR = REPO_ROOT / "scripts" / "pdes"
for entry in (SRC_DIR, PDES_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import sfg_bbm_21 as sfg  # noqa: E402
from nnsca.search.identity_rules import IDENTITY_RULES, identity_rule_ids  # noqa: E402

X, T = sfg.X, sfg.T


def serialize_residual_terms(residual: sp.Expr) -> dict:
    """Expand a residual into stable-ID additive terms for the planning LLM."""
    expanded = sp.expand(sp.together(residual))
    if expanded == 0:
        return {"terms": []}
    terms = [sp.expand(term) for term in sp.Add.make_args(expanded)]
    terms.sort(key=lambda term: sp.srepr(term))
    return {
        "terms": [
            {"id": f"term_{index:04d}", "expression": sp.sstr(term)}
            for index, term in enumerate(terms)
        ]
    }


def _execute_rewrites(residual: sp.Expr, rewrites) -> tuple[sp.Expr, str | None]:
    current = sp.expand(sp.together(residual))
    for rule_id in rewrites:
        if rule_id not in IDENTITY_RULES:
            return current, f"unknown identity rule id {rule_id!r}"
        try:
            current = sp.expand(
                sp.together(IDENTITY_RULES[rule_id].executor(current)),
                power_exp=False,
            )
        except Exception as exc:  # noqa: BLE001
            return current, f"rewrite {rule_id!r} failed: {type(exc).__name__}: {exc}"
    return current, None


def _apply_common_factor(
    residual: sp.Expr, common_factor: sp.Expr
) -> tuple[sp.Expr, str | None]:
    if common_factor == 0:
        return residual, "common_factor is zero"
    try:
        rational = sp.together(residual / common_factor)
        numerator, denominator = sp.fraction(rational)
        if denominator != 1:
            return residual, "common_factor does not divide the rewritten residual"
        divided = sp.expand(numerator)
    except Exception as exc:  # noqa: BLE001
        return residual, f"common_factor division failed: {type(exc).__name__}: {exc}"
    try:
        if sp.expand(residual - common_factor * divided) != 0:
            return residual, "common_factor does not divide the rewritten residual"
    except Exception as exc:  # noqa: BLE001
        return residual, f"common_factor divisibility check failed: {type(exc).__name__}: {exc}"
    return divided, None


def _parse_common_factor(expression: str) -> sp.Expr:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("common_factor must be a non-empty string")
    try:
        return sp.sympify(expression, locals={"x": X, "t": T})
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"could not parse {expression!r}: {exc}") from exc


def extract_factorization_equations(
    residual: sp.Expr,
    plan: dict,
    parameter_symbols=None,
    x: sp.Symbol | None = None,
    t: sp.Symbol | None = None,
) -> dict:
    """Execute and validate one rewrites-only LLM factorization plan.

    ``parameter_symbols`` is accepted for compatibility with the prior
    contract but is not used by the machine atomizer.  The result contains
    deduplicated coefficient equations and the automatically discovered basis.
    """
    x = x if x is not None else X
    t = t if t is not None else T
    result: dict = {
        "ok": False,
        "error": None,
        "equations": [],
        "basis": [],
        "atoms": [],
        "common_factor": None,
        "residual_after": None,
    }

    if not isinstance(plan, dict):
        result["error"] = "plan is not a JSON object"
        return result
    if not isinstance(plan.get("rewrites"), list):
        result["error"] = "rewrites must be a list"
        return result
    if plan.get("common_factor") not in (None, ""):
        if not isinstance(plan["common_factor"], str):
            result["error"] = "common_factor must be null or a string"
            return result
    if "notes" in plan and not isinstance(plan.get("notes"), list):
        result["error"] = "notes must be a list"
        return result

    rewrites = list(plan["rewrites"])
    current, error = _execute_rewrites(residual, rewrites)
    if error is not None:
        result["error"] = error
        return result

    if plan.get("common_factor") not in (None, ""):
        try:
            common_factor = _parse_common_factor(str(plan["common_factor"]))
        except ValueError as exc:
            result["error"] = f"common_factor: {exc}"
            return result
        current, error = _apply_common_factor(current, common_factor)
        if error is not None:
            result["error"] = error
            return result
        result["common_factor"] = sp.sstr(common_factor)

    result["residual_after"] = sp.sstr(current)
    extraction = sfg._extract_coefficient_equations(current, x, t)
    if extraction is None:
        result["error"] = "coefficient extraction returned no result"
        return result
    equations, basis, inner_error = extraction
    if inner_error is not None:
        result["error"] = inner_error
        return result

    result.update(
        {
            "ok": True,
            "error": None,
            "equations": equations,
            "basis": basis,
            "atoms": [
                {"name": str(symbol), "symbol": str(symbol)}
                for symbol in basis
            ],
        }
    )
    return result


__all__ = [
    "serialize_residual_terms",
    "extract_factorization_equations",
    "identity_rule_ids",
]
