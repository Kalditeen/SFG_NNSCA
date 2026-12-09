"""Focused tests for the common candidate pool and parameterized PDE runtimes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import sympy as sp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/sigs_mpl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pdes.ch import CH_RUNTIME  # noqa: E402
from pdes.gardner import GARDNER_RUNTIME  # noqa: E402
from pdes.kdv import KDV_RUNTIME  # noqa: E402
from sfg.grammar_pool import (  # noqa: E402
    CommonPoolConfig,
    generate_common_candidates,
)


def _motif_only_config() -> CommonPoolConfig:
    return CommonPoolConfig(
        include_seeds=False,
        include_template_derivatives=False,
        include_motifs=True,
    )


def test_common_pool_deduplicates_motifs() -> None:
    candidates = generate_common_candidates(_motif_only_config())
    assert candidates
    signatures = [candidate.signature() for candidate in candidates]
    assert len(signatures) == len(set(signatures))


def test_common_pool_contains_maple_ch_graph_shape() -> None:
    candidates = generate_common_candidates(_motif_only_config())
    matching = [
        candidate
        for candidate in candidates
        if candidate.metadata.get("generation_rule") == "two_layer_activation_motif"
        and candidate.metadata.get("phase_count") == 3
        and candidate.metadata.get("source_activations") == ["identity", "square", "cosh"]
        and candidate.metadata.get("terminal") == "exp"
    ]
    assert matching
    assert matching[0].activation_functions() == {
        "g0": "identity",
        "g1": "square",
        "g2": "cosh",
        "terminal": "exp",
    }
    ir = matching[0]
    assert all(ir.nodes[node_id].bias == 0 for node_id in ("g0", "g1", "g2", "terminal"))
    assert all(ir.edges[(phase_id, node_id)].weight == 1 for phase_id, node_id in [("p1", "g0"), ("p2", "g1"), ("p3", "g2")])
    assert ir.edges[("g0", "terminal")].weight == sp.Symbol("w_g0__terminal")


def test_ch_runtime_treats_kappa_as_unknown() -> None:
    prepared = CH_RUNTIME.prepare()
    assert [str(symbol) for symbol in prepared.unknown_symbols] == ["kappa"]
    assert prepared.fixed_parameters == {}

    x, t = sp.symbols("x t", real=True)
    residual = prepared.residual_fn(sp.exp(x - t))
    kappa = sp.Symbol("kappa", real=True)
    assert kappa in residual.free_symbols
    assert sp.simplify(residual - 2 * kappa * sp.exp(x - t)) == 0


def test_kdv_runtime_keeps_fixed_parameters_bound() -> None:
    prepared = KDV_RUNTIME.prepare()
    assert prepared.unknown_symbols == []
    assert prepared.fixed_parameters == {"alpha": sp.Integer(6), "beta": sp.Integer(1)}

    x, t = sp.symbols("x t", real=True)
    u = 2 * sp.sech(x - 4 * t) ** 2
    expected = sp.diff(u, t) + 6 * u * sp.diff(u, x) + sp.diff(u, x, 3)
    assert sp.simplify(prepared.residual_fn(u) - expected) == 0


def test_gardner_runtime_keeps_fixed_parameters_bound() -> None:
    prepared = GARDNER_RUNTIME.prepare()
    assert prepared.unknown_symbols == []
    assert set(prepared.fixed_parameters) == {"alpha", "beta", "gamma"}

    x, t = sp.symbols("x t", real=True)
    residual = prepared.residual_fn(sp.exp(x - t))
    assert sp.simplify(residual - sp.exp(x - t) ** 2 * (1 + sp.exp(x - t))) == 0
