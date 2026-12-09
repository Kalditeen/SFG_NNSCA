"""Deterministic shared-affine two-node Gardner candidate generator for V10.

The generated candidates are first-class ``NetworkIR`` objects.  The two
compute nodes of a shared-affine candidate both source the same phase node, so
their preactivations are the identical affine expression ``a*x + b*t + d``.
Jacobi nodes additionally share the elliptic parameter through
``NetworkIR.special_parameter_scope``.
"""

from __future__ import annotations

import sympy as sp

from sfg.network_ir import Edge, NetworkIR, OutputTerm

PHASE_ID = "pA"
SCOPE_ID = "shared"

_PAIRS = (
    ("cn_sn", "JacobiCN", "JacobiSN"),
    ("cn_dn", "JacobiCN", "JacobiDN"),
    ("sn_dn", "JacobiSN", "JacobiDN"),
    ("sech_tanh", "sech", "tanh"),
)


def _phase(ir: NetworkIR) -> NetworkIR:
    ir.add_phase(
        PHASE_ID,
        x_weight=sp.Symbol("a"),
        t_weight=sp.Symbol("b"),
        bias=sp.Symbol("d"),
    )
    return ir


def _fixed_edge(ir: NetworkIR, target: str) -> NetworkIR:
    ir.edges[(PHASE_ID, target)] = Edge(
        edge_id=f"edge_{PHASE_ID}__{target}",
        source=PHASE_ID,
        target=target,
        weight=sp.Integer(1),
    )
    return ir


def _single(ir_id: str, activation: str) -> NetworkIR:
    ir = NetworkIR(ir_id=ir_id)
    _phase(ir)
    ir.add_compute("n1", activation, [PHASE_ID], bias=sp.Integer(0))
    _fixed_edge(ir, "n1")
    ir.output_terms = [OutputTerm(source="n1", weight=sp.Symbol("w1"))]
    ir.output_bias = sp.Symbol("c0")
    ir.validate()
    return ir


def _pair(ir_id: str, first: str, second: str, shared_special: bool) -> NetworkIR:
    ir = NetworkIR(ir_id=ir_id)
    _phase(ir)
    ir.add_compute("n1", first, [PHASE_ID], bias=sp.Integer(0))
    ir.add_compute("n2", second, [PHASE_ID], bias=sp.Integer(0))
    _fixed_edge(ir, "n1")
    _fixed_edge(ir, "n2")
    ir.output_terms = [
        OutputTerm(source="n1", weight=sp.Symbol("w1")),
        OutputTerm(source="n2", weight=sp.Symbol("w2")),
    ]
    ir.output_bias = sp.Symbol("c0")
    if shared_special:
        ir.special_parameter_scope = {"n1": SCOPE_ID, "n2": SCOPE_ID}
    ir.validate()
    return ir


def gardner_nnsca_shared_affine_candidates() -> list[NetworkIR]:
    """Return the nine deterministic V10 candidates in fixed order."""
    candidates = [
        _single("single_JacobiCN", "JacobiCN"),
        _single("single_JacobiSN", "JacobiSN"),
        _single("single_JacobiDN", "JacobiDN"),
        _single("single_sech", "sech"),
        _single("single_tanh", "tanh"),
    ]
    for suffix, first, second in _PAIRS:
        shared_special = first.startswith("Jacobi") and second.startswith("Jacobi")
        candidates.append(
            _pair(f"add_shared_{suffix}", first, second, shared_special=shared_special)
        )
    return candidates


def shared_affine_candidate_names() -> list[str]:
    return [candidate.ir_id for candidate in gardner_nnsca_shared_affine_candidates()]
