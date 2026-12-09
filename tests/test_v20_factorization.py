"""Focused tests for the rewrites-only V20 LLM factorization contract.

No test in this module contacts an LLM API.  LLM behavior is represented by
small, deterministic plan dictionaries.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import sympy as sp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sigs_mpl")

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT / "scripts", ROOT / "scripts" / "pdes"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import sfg_bbm_21 as sfg  # noqa: E402
from nnsca.compiler.ansatz_compiler import AnsatzCompiler  # noqa: E402
from nnsca.search.factorization_extractor import (  # noqa: E402
    extract_factorization_equations,
)
from nnsca.search.identity_rules import (  # noqa: E402
    IDENTITY_RULES,
    identity_rule_ids,
)
from pdes.gardner import gardner_residual  # noqa: E402
from sfg.candidate_manager import CandidateManager  # noqa: E402
from sfg.nnsca_cascade import build_nnsca_cascade  # noqa: E402

import run_gardner_nnsca_factor as runner  # noqa: E402

X, T = sp.symbols("x t", real=True)


class _FakeUnavailableClient:
    def available(self) -> bool:
        return False


def _sech_residual():
    x, t = sp.symbols("x t", real=True)
    b, w, c0, c1, c2 = sp.symbols("b w c0 c1 c2")
    phase = b + w * x
    residual = c0 * sp.sech(phase) ** 2 + c1 * sp.tanh(phase) ** 2 + c2
    return x, t, phase, residual, [b, w, c0, c1, c2]


def test_all_identity_rules_are_preverified() -> None:
    assert IDENTITY_RULES
    assert len(IDENTITY_RULES) == len(identity_rule_ids())
    assert all(rule.preverified for rule in IDENTITY_RULES.values())

def test_exp_add_expand_executor_expands_additive_phase() -> None:
    a, b = sp.symbols("a b", real=True)
    rewritten = IDENTITY_RULES["exp_add_expand"].executor(sp.exp(a + b))
    assert sp.expand(rewritten - sp.exp(a) * sp.exp(b)) == 0


def test_rewrites_only_plan_extracts_coefficient_equations() -> None:
    x, t, _phase, residual, params = _sech_residual()
    plan = {
        "rewrites": ["sech2_to_tanh2"],
        "common_factor": None,
        "notes": [],
    }
    result = extract_factorization_equations(residual, plan, params, x, t)
    assert result["ok"], result["error"]
    text = [sp.sstr(equation) for equation in result["equations"]]
    assert "-c0 + c1" in text
    assert "c0 + c2" in text


def test_legacy_atoms_field_is_optional_and_ignored() -> None:
    x, t, phase, residual, params = _sech_residual()
    plan = {
        "rewrites": ["sech2_to_tanh2"],
        "atoms": [{"name": "A0", "expression": f"tanh({sp.sstr(phase)})"}],
        "common_factor": None,
    }
    result = extract_factorization_equations(residual, plan, params, x, t)
    assert result["ok"], result["error"]


def test_unknown_rule_id_is_invalid() -> None:
    x, t, _phase, residual, params = _sech_residual()
    plan = {"rewrites": ["no_such_rule"], "common_factor": None}
    result = extract_factorization_equations(residual, plan, params, x, t)
    assert not result["ok"]
    assert "unknown identity rule id" in result["error"]


def test_bad_common_factor_is_invalid() -> None:
    x, t, _phase, residual, params = _sech_residual()
    plan = {
        "rewrites": ["sech2_to_tanh2"],
        "common_factor": "x",
    }
    result = extract_factorization_equations(residual, plan, params, x, t)
    assert not result["ok"]


def test_deep_composite_rewrites_only_matches_baseline() -> None:
    compiler = AnsatzCompiler()
    ir = build_nnsca_cascade(
        (2, 2, 2, 1),
        (("JacobiCN", "JacobiCN"), ("exp", "exp")),
    )
    expression = compiler.compile_ir(ir).expression
    residual = gardner_residual(expression)
    baseline_equations, baseline_basis, baseline_error = sfg._extract_coefficient_equations(
        residual, X, T
    )
    assert baseline_error is None
    assert baseline_equations

    unknown = sorted(expression.free_symbols - {X, T}, key=lambda symbol: str(symbol))
    result = extract_factorization_equations(
        residual,
        {"rewrites": [], "common_factor": None},
        unknown,
        X,
        T,
    )
    assert result["ok"], result["error"]
    assert len(result["equations"]) == len(baseline_equations)
    assert len(result["basis"]) == len(baseline_basis)


def test_llm_unavailable_falls_back_without_error() -> None:
    ir = build_nnsca_cascade((2, 3, 1), ("JacobiCN", "JacobiCN", "JacobiCN"))
    expression = AnsatzCompiler().compile_ir(ir).expression
    residual = gardner_residual(expression)
    unknown = sorted(expression.free_symbols - {X, T}, key=lambda symbol: str(symbol))

    class Record:
        network_ir = ir

    attempts, branches, available = runner._run_llm_attempts(
        expression,
        residual,
        unknown,
        Record(),
        _FakeUnavailableClient(),
        num_attempts=3,
        extract_timeout=5.0,
        solve_timeout=5.0,
        llm_timeout=5.0,
    )
    assert available is False
    assert attempts and attempts[0]["status"] == "unavailable"
    assert branches == []


def test_verified_branch_has_zero_raw_gardner_residual() -> None:
    ir = build_nnsca_cascade((2, 3, 1), ("JacobiCN", "JacobiCN", "JacobiCN"))
    expression = AnsatzCompiler().compile_ir(ir).expression
    constraints = {
        sp.Symbol("c0"): sp.Rational(-1, 2),
        sp.Symbol("c_h1_0"): sp.Integer(0),
        sp.Symbol("c_h1_1"): sp.Integer(0),
        sp.Symbol("m_h1_2"): sp.sympify("c_h1_2**2/(6*w_p0__h1_2**2)"),
        sp.Symbol("w_p1__h1_2"): sp.sympify(
            "-c_h1_2**2*w_p0__h1_2/3 + w_p0__h1_2**3 + w_p0__h1_2/4"
        ),
    }
    verified = runner._verify_solution_dicts(expression, [constraints])
    assert verified
    _, branch = verified[0]
    assert "JacobiCN" in branch["expression"]
    substituted = sp.expand(expression.subs(constraints))
    assert runner._is_x_t_dependent(substituted)


def test_complex_branch_is_filtered() -> None:
    branch = {"expression": "x + I*t", "constraints": {"a": "I"}}
    assert runner._branch_has_complex(branch)
    branch = {"expression": "x + t", "constraints": {"a": "1"}}
    assert not runner._branch_has_complex(branch)


def test_baseline_candidate_reproduces_known_jacobi_branch() -> None:
    compiler = AnsatzCompiler()
    manager = CandidateManager(compiler=compiler)
    ir = build_nnsca_cascade((2, 3, 1), ("JacobiCN", "JacobiCN", "JacobiCN"))
    manager.register(ir, generation_method="test", random_seed=0)
    manager.compile_all()
    record = manager.unique_records()[0]
    result = runner._process_candidate(
        record,
        compiler,
        _FakeUnavailableClient(),
        extract_timeout=20.0,
        solve_timeout=30.0,
        residual_timeout=20.0,
        llm_timeout=5.0,
        num_attempts=0,
    )
    assert result["status"] == "EXACT_VERIFIED"
    assert result["baseline"]["verified_branch_count"] >= 1
    assert len(result["exact_solutions"]) == result["baseline"]["verified_branch_count"]
    assert any(
        "JacobiCN" in branch["expression"] for branch in result["exact_solutions"]
    )
