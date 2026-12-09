"""Machine-executable identity registry for LLM-driven residual factoring.

The LLM may only reference ``rule_id`` values present here.  Every rule has a
deterministic executor that structurally rewrites the residual, a stable
mathematical description, and a preverification record.  The registry itself
never solves anything and never claims a solution; the final raw-PDE
back-substitution check in the solver is the only acceptance gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import sympy as sp

from sigs.jacobi import JacobiCN, JacobiDN, JacobiSN, reduce_jacobi_powers

_Z = sp.Wild("z")
_M = sp.Wild("m")


@dataclass(frozen=True)
class IdentityRule:
    rule_id: str
    function_type: str
    expression: str
    condition: str
    executor: Callable[[sp.Expr], sp.Expr]
    preverified: bool


def _rewrite(expr: sp.Expr, pattern: sp.Expr, replacement) -> sp.Expr:
    """Structural rewrite with a callable or expression replacement."""
    return sp.expand(expr.replace(pattern, replacement), power_exp=False)


def _id_sech2_to_tanh2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.sech(_Z) ** 2, lambda z: 1 - sp.tanh(z) ** 2)


def _id_tanh2_to_sech2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.tanh(_Z) ** 2, lambda z: 1 - sp.sech(z) ** 2)


def _id_cosh2_to_sinh2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.cosh(_Z) ** 2, lambda z: 1 + sp.sinh(z) ** 2)


def _id_sinh2_to_cosh2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.sinh(_Z) ** 2, lambda z: sp.cosh(z) ** 2 - 1)


def _id_sin2_to_cos2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.sin(_Z) ** 2, lambda z: 1 - sp.cos(z) ** 2)


def _id_cos2_to_sin2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.cos(_Z) ** 2, lambda z: 1 - sp.sin(z) ** 2)


def _id_tan_to_sin_cos(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.tan(_Z), lambda z: sp.sin(z) / sp.cos(z))


def _id_sech_to_cosh(expr: sp.Expr) -> sp.Expr:
    return _rewrite(expr, sp.sech(_Z), lambda z: 1 / sp.cosh(z))


def _id_exp_add_expand(expr: sp.Expr) -> sp.Expr:
    def _expand_additive_phase(z: sp.Expr) -> sp.Expr:
        if z.is_Add:
            return sp.prod(sp.exp(term) for term in z.args)
        return sp.exp(z)

    return _rewrite(expr, sp.exp(_Z), _expand_additive_phase)


def _id_sn2_to_cn2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(
        expr,
        JacobiSN(_Z, _M) ** 2,
        lambda z, m: 1 - JacobiCN(z, m) ** 2,
    )


def _id_cn2_to_sn2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(
        expr,
        JacobiCN(_Z, _M) ** 2,
        lambda z, m: 1 - JacobiSN(z, m) ** 2,
    )


def _id_dn2_to_sn2(expr: sp.Expr) -> sp.Expr:
    return _rewrite(
        expr,
        JacobiDN(_Z, _M) ** 2,
        lambda z, m: 1 - m * JacobiSN(z, m) ** 2,
    )


def _id_jacobi_power_reduce(expr: sp.Expr) -> sp.Expr:
    return sp.expand(reduce_jacobi_powers(expr), power_exp=False)


def _identity_zero(difference: sp.Expr, function_type: str) -> bool:
    """Check one concrete identity without trusting arbitrary simplifiers."""
    for candidate in (
        difference,
        sp.expand(difference),
        sp.trigsimp(difference),
    ):
        if candidate == 0:
            return True
    if function_type == "Jacobi":
        try:
            if sp.expand(reduce_jacobi_powers(difference)) == 0:
                return True
        except Exception:
            pass
    try:
        return bool(sp.expand(sp.together(difference)) == 0)
    except Exception:
        return False


def _verify_hyperbolic_pairs() -> bool:
    z = sp.Symbol("z", real=True)
    identities = [
        sp.sech(z) ** 2 - (1 - sp.tanh(z) ** 2),
        sp.cosh(z) ** 2 - (1 + sp.sinh(z) ** 2),
        sp.sin(z) ** 2 - (1 - sp.cos(z) ** 2),
        sp.tan(z) - sp.sin(z) / sp.cos(z),
        sp.sech(z) - 1 / sp.cosh(z),
    ]
    return all(_identity_zero(difference, "elementary") for difference in identities)


def _verify_exp_rule() -> bool:
    a = sp.Symbol("a", real=True)
    b = sp.Symbol("b", real=True)
    difference = sp.exp(a + b) - sp.exp(a) * sp.exp(b)
    return _identity_zero(difference, "exp")


def _verify_jacobi_pairs() -> bool:
    z = sp.Symbol("z", real=True)
    m = sp.Symbol("m", real=True)
    identities = [
        JacobiSN(z, m) ** 2 - (1 - JacobiCN(z, m) ** 2),
        JacobiDN(z, m) ** 2 - (1 - m * JacobiSN(z, m) ** 2),
    ]
    return all(_identity_zero(difference, "Jacobi") for difference in identities)


def _verify_jacobi_power_reduce() -> bool:
    z = sp.Symbol("z", real=True)
    m = sp.Symbol("m", real=True)
    target = (1 - JacobiSN(z, m) ** 2) ** 2
    difference = reduce_jacobi_powers(JacobiCN(z, m) ** 4 - target)
    return _identity_zero(difference, "Jacobi")


def _build_rules() -> dict[str, IdentityRule]:
    sech_preverified = _verify_hyperbolic_pairs()
    exp_preverified = _verify_exp_rule()
    jacobi_preverified = _verify_jacobi_pairs()
    jacobi_reduce_preverified = _verify_jacobi_power_reduce()

    rules: list[IdentityRule] = [
        IdentityRule(
            "sech2_to_tanh2", "sech/tanh", "sech(z)^2 = 1 - tanh(z)^2",
            "z arbitrary symbolic expression", _id_sech2_to_tanh2,
            sech_preverified,
        ),
        IdentityRule(
            "tanh2_to_sech2", "sech/tanh", "tanh(z)^2 = 1 - sech(z)^2",
            "z arbitrary symbolic expression", _id_tanh2_to_sech2,
            sech_preverified,
        ),
        IdentityRule(
            "cosh2_to_sinh2", "cosh/sinh", "cosh(z)^2 = 1 + sinh(z)^2",
            "z arbitrary symbolic expression", _id_cosh2_to_sinh2,
            sech_preverified,
        ),
        IdentityRule(
            "sinh2_to_cosh2", "cosh/sinh", "sinh(z)^2 = cosh(z)^2 - 1",
            "z arbitrary symbolic expression", _id_sinh2_to_cosh2,
            sech_preverified,
        ),
        IdentityRule(
            "sin2_to_cos2", "sin/cos", "sin(z)^2 = 1 - cos(z)^2",
            "z arbitrary symbolic expression", _id_sin2_to_cos2,
            sech_preverified,
        ),
        IdentityRule(
            "cos2_to_sin2", "sin/cos", "cos(z)^2 = 1 - sin(z)^2",
            "z arbitrary symbolic expression", _id_cos2_to_sin2,
            sech_preverified,
        ),
        IdentityRule(
            "tan_to_sin_cos", "tan", "tan(z) = sin(z)/cos(z)",
            "cos(z) != 0", _id_tan_to_sin_cos,
            sech_preverified,
        ),
        IdentityRule(
            "sech_to_cosh", "sech", "sech(z) = 1/cosh(z)",
            "cosh(z) != 0", _id_sech_to_cosh,
            sech_preverified,
        ),
        IdentityRule(
            "exp_add_expand", "exp", "exp(a+b) = exp(a)*exp(b)",
            "phase must be an additive affine expression", _id_exp_add_expand,
            exp_preverified,
        ),
        IdentityRule(
            "sn2_to_cn2", "Jacobi", "sn(z,m)^2 = 1 - cn(z,m)^2",
            "z, m arbitrary; m is the elliptic parameter", _id_sn2_to_cn2,
            jacobi_preverified,
        ),
        IdentityRule(
            "cn2_to_sn2", "Jacobi", "cn(z,m)^2 = 1 - sn(z,m)^2",
            "z, m arbitrary; m is the elliptic parameter", _id_cn2_to_sn2,
            jacobi_preverified,
        ),
        IdentityRule(
            "dn2_to_sn2", "Jacobi", "dn(z,m)^2 = 1 - m*sn(z,m)^2",
            "z, m arbitrary; m is the elliptic parameter", _id_dn2_to_sn2,
            jacobi_preverified,
        ),
        IdentityRule(
            "jacobi_power_reduce", "Jacobi",
            "reduce cn^n/dn^n powers to sn via cn^2=1-sn^2, dn^2=1-m*sn^2",
            "z, m arbitrary; m is the elliptic parameter", _id_jacobi_power_reduce,
            jacobi_reduce_preverified,
        ),
    ]
    return {rule.rule_id: rule for rule in rules}


IDENTITY_RULES: dict[str, IdentityRule] = _build_rules()


def identity_rule_ids() -> list[str]:
    return sorted(IDENTITY_RULES)


def rule_catalog() -> dict:
    """JSON-ready catalog sent to the planning LLM."""
    return {
        "identity_rules": [
            {
                "rule_id": rule.rule_id,
                "function_type": rule.function_type,
                "expression": rule.expression,
                "condition": rule.condition,
                "preverified": rule.preverified,
            }
            for rule in IDENTITY_RULES.values()
        ]
    }


__all__ = ["IdentityRule", "IDENTITY_RULES", "identity_rule_ids", "rule_catalog"]
