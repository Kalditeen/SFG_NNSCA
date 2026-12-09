"""Focused tests for V19 three-node interactions and CH/KdV entries."""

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

from nnsca.compiler.ansatz_compiler import AnsatzCompiler  # noqa: E402
from nnsca.search.automatic_solver import AutomaticSolverConfig  # noqa: E402
from pdes.ch import ch_residual  # noqa: E402
from pdes.kdv import kdv_residual  # noqa: E402
from sfg.nnsca_cascade import (  # noqa: E402
    build_three_node_interaction_ir,
    triple_interaction_candidates,
    v19_pde_candidates,
)


def test_three_node_interaction_keeps_single_pair_and_triple_outputs() -> None:
    ir = build_three_node_interaction_ir(("sech", "tanh", "exp"))
    sources = [term.source for term in ir.output_terms]
    assert sources == ["h1_0", "h1_1", "h1_2", "m_01", "m_02", "m_12", "m_012"]
    assert set(ir.products) == {"m_01", "m_02", "m_12", "m_012"}
    expression = AnsatzCompiler().compile_ir(ir).expression
    assert len(ir.output_terms) == 7
    assert expression.has(sp.sech)
    assert expression.has(sp.tanh)
    assert expression.has(sp.exp)


def test_triple_interaction_candidates_are_deterministic() -> None:
    first = triple_interaction_candidates(max_candidates=6)
    second = triple_interaction_candidates(max_candidates=6)
    assert [candidate.ir_id for candidate in first] == [
        candidate.ir_id for candidate in second
    ]
    assert all(candidate.metadata["widths"] == [2, 3, 1] for candidate in first)


def test_v19_pde_candidates_cover_four_architectures() -> None:
    candidates = v19_pde_candidates(("sech", "tanh"))
    widths = {tuple(candidate.metadata["widths"]) for candidate in candidates}
    assert widths == {(2, 3, 1), (2, 2, 2, 1), (2, 3, 2, 1), (2, 3, 2, 1, 1)}


def test_ch_residual_definition() -> None:
    x, t = sp.symbols("x t", real=True)
    u = sp.sin(x) * sp.cos(t)
    expected = (
        sp.diff(u, t)
        + 2 * sp.diff(u, x)
        - sp.diff(u, t, x, 2)
        + 3 * u * sp.diff(u, x)
        - 2 * sp.diff(u, x) * sp.diff(u, x, 2)
        - u * sp.diff(u, x, 3)
    )
    assert sp.simplify(ch_residual(u, 1) - expected) == 0


def test_kdv_residual_accepts_classical_sech2_soliton() -> None:
    x, t = sp.symbols("x t", real=True)
    c = sp.Integer(2)
    u = (c / 2) * sp.sech(sp.sqrt(c) / 2 * (x - c * t)) ** 2
    assert sp.simplify(kdv_residual(u)) == 0


def test_automatic_solver_config_accepts_runtime_residual() -> None:
    config = AutomaticSolverConfig(
        residual_fn=kdv_residual,
        pde_equation="u_t + 6*u*u_x + u_xxx = 0",
    )
    assert config.residual_fn is kdv_residual
    assert config.pde_equation == "u_t + 6*u*u_x + u_xxx = 0"
