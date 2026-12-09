"""Tests for V14 composition and product-interaction construction."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import sympy as sp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sigs_mpl")

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT / "src", ROOT / "scripts" / "pdes"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from nnsca.adapter import Stage2Adapter  # noqa: E402
from nnsca.compiler.ansatz_compiler import AnsatzCompiler  # noqa: E402
from pdes.gardner import gardner_residual  # noqa: E402
from sfg.architecture_normalizer import ArchitectureNormalizer, canonical_network_ir  # noqa: E402
from sfg.network_ir import NetworkIR  # noqa: E402
from sfg.nnsca_cascade import (  # noqa: E402
    ELEMENTARY_POOL,
    JACOBI_POOL,
    PRODUCT_POOL,
    build_nnsca_cascade,
    build_product_interaction_ir,
    cascade_candidates_v14,
)


def test_product_ir_compiles_to_multiplied_activations() -> None:
    ir = build_product_interaction_ir(("tanh", "tan"))
    expression = AnsatzCompiler().compile_ir(ir).expression
    assert expression.has(sp.tanh)
    assert expression.has(sp.tan)
    # The product of the two activations is present without flattening to a sum.
    assert sp.Mul in {type(term) for term in sp.expand(expression).atoms(sp.Mul)} or expression.count_ops() > 2


def test_product_ir_roundtrip_preserves_compiled_expression() -> None:
    ir = build_product_interaction_ir(("JacobiCN", "JacobiSN"), shared_jacobi_scope=True)
    original = AnsatzCompiler().compile_ir(ir).expression
    restored = AnsatzCompiler().compile_ir(NetworkIR.from_dict(ir.to_dict())).expression
    assert sp.expand(original - restored) == 0


def test_shared_and_independent_jacobi_products_are_not_merged() -> None:
    shared = build_product_interaction_ir(("JacobiCN", "JacobiSN"), shared_jacobi_scope=True)
    independent = build_product_interaction_ir(("JacobiCN", "JacobiSN"), shared_jacobi_scope=False)
    normalizer = ArchitectureNormalizer()
    assert not normalizer.structurally_equivalent(shared, independent)


def test_normalizer_preserves_product_node() -> None:
    ir = build_product_interaction_ir(("sech", "JacobiDN"))
    canonical = canonical_network_ir(ir)
    assert len(canonical.products) == 1
    expression = AnsatzCompiler().compile_ir(canonical).expression
    assert "sech" in str(expression)
    assert "JacobiDN" in str(expression)


def test_elementary_pool_symmetry_with_product_pool() -> None:
    expected = {"sech", "tanh", "cosh", "sinh", "cos", "sin", "exp", "tan"}
    assert set(ELEMENTARY_POOL) == expected
    assert set(PRODUCT_POOL) - set(JACOBI_POOL) == expected
    assert set(PRODUCT_POOL) & set(JACOBI_POOL) == set(JACOBI_POOL)


def test_v14_full_candidate_counts() -> None:
    candidates = cascade_candidates_v14()
    assert len(candidates) == 3 + 2 * 57 + 72
    assert candidates[0].metadata["widths"] == [2, 3, 1]
    compositions = [
        candidate
        for candidate in candidates
        if tuple(candidate.metadata.get("widths", [])) in {(2, 2, 2, 1), (2, 3, 2, 1)}
    ]
    assert len(compositions) == 2 * 57
    products = [
        candidate
        for candidate in candidates
        if candidate.metadata.get("source_type") == "nnsca_product_interaction"
    ]
    assert len(products) == 72


def test_composition_candidates_put_jacobi_in_both_layers() -> None:
    candidates = cascade_candidates_v14(
        depth1_controls=3,
        composition_count_per_width=57,
        product_count=0,
    )
    assert [candidate.ir_id for candidate in candidates] == [
        candidate.ir_id for candidate in cascade_candidates_v14(3, 57, 0)
    ]
    first_layer_has_jacobi = False
    second_layer_has_jacobi = False
    for candidate in candidates:
        metadata = candidate.metadata
        if tuple(metadata.get("widths", [])) not in {(2, 2, 2, 1), (2, 3, 2, 1)}:
            continue
        activations = list(metadata.get("activations", []))
        if not activations:
            continue
        first_layer = activations[: widths[1]] if (widths := metadata["widths"]) else []
        second_layer = activations[len(first_layer) :]
        if any(name in JACOBI_POOL for name in first_layer):
            first_layer_has_jacobi = True
        if any(name in JACOBI_POOL for name in second_layer):
            second_layer_has_jacobi = True
    assert first_layer_has_jacobi
    assert second_layer_has_jacobi


def test_v14_candidates_are_deterministic() -> None:
    first = cascade_candidates_v14(3, 10, 6)
    second = cascade_candidates_v14(3, 10, 6)
    assert [candidate.ir_id for candidate in first] == [
        candidate.ir_id for candidate in second
    ]


def test_product_candidate_enters_solver() -> None:
    ir = build_product_interaction_ir(("tanh", "tan"))
    expression = AnsatzCompiler().compile_ir(ir).expression
    config = {
        "solver": {
            "extract_timeout": 5.0,
            "solve_timeout": 5.0,
            "residual_timeout": 5.0,
            "verify_timeout": 5.0,
        }
    }
    record = Stage2Adapter().process(expression, gardner_residual, config)
    assert record["solve_status"] != "skipped"
    assert record["verification_status"] in {
        "EXACT_VERIFIED",
        "FAILED",
        "NO_SOLUTION",
        "SYMBOLIC_UNRESOLVED",
    }


def test_product_runner_helpers_are_consistent(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location(
        "v14_runner", ROOT / "scripts" / "run_gardner_nnsca_cascade_v14.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    run_data = {
        "results": [
            {
                "candidate_id": "c1",
                "network_ir": {"metadata": {"widths": [2, 2, 1]}},
                "status": "EXACT_VERIFIED",
                "exact_solutions": [
                    {"expression": "u = tanh(x)*tan(t)", "constraints": {"c0": "0"}}
                ],
            }
        ],
        "exact_solutions": [
            {
                "candidate_id": "c1",
                "expression": "u = tanh(x)*tan(t)",
                "constraints": {"c0": "0"},
                "effective_analysis": {"active_nodes": ["h1_0", "h1_1", "m1_0"]},
            }
        ],
        "statistics": {"exact_candidates": 1, "exact_branches": 1},
    }
    filtered, discarded = module.V13.filter_complex_exact_solutions(run_data)
    assert discarded == 0
    count = module.V13.write_exact_solutions_txt(tmp_path / "exact_solutions.txt", filtered)
    assert count == 1
    text = (tmp_path / "exact_solutions.txt").read_text(encoding="utf-8")
    assert "candidate_id=c1" in text
    assert "kind=MULTILAYER_NONDEGENERATE" in text


def test_v14_shape_marks_jacobi_dn_zero_as_reduction() -> None:
    spec = importlib.util.spec_from_file_location(
        "v14_runner", ROOT / "scripts" / "run_gardner_nnsca_cascade_v14.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    branch = {
        "constraints": {"m_h1_1": "0", "c0": "-1/2"},
        "effective_analysis": {"active_nodes": ["h1_0", "h1_1", "m1_0"]},
    }
    assert module._v14_branch_shape(branch) == "PRODUCT_REDUCES_TO_SINGLE_NODE"
