"""Deterministic common candidate pool for shallow-water PDE search.

The pool is intentionally PDE-independent.  It combines the existing paper
templates, non-travelling-wave templates, and a bounded two-layer graph motif
enumeration over affine phases and elementary/Jacobi activations.  Structures
that are unsuitable for a particular PDE are expected to be rejected later by
the symbolic solver, not by a PDE-specific candidate filter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools

from sfg.network_ir import NetworkIR
from sfg.network_ir import Edge
from sfg.paper_templates import paper_templates
from sfg.nontraveling import nontraveling_templates

COMMON_ACTIVATION_POOL = (
    "identity",
    "square",
    "exp",
    "tanh",
    "sech",
    "sech_pow2",
    "tanh_pow2",
    "cosh",
    "sinh",
    "sin",
    "cos",
    "tan",
    # "log",
    "JacobiCN",
    "JacobiSN",
    "JacobiDN",
    "JacobiCN_pow2",
)

# Ordering matters: the first phase-count/source-combination blocks cover the
# two-layer compositions most likely to match published NNSCA ansaetze.
PRIMARY_MOTIF_BASE_POOL = (
    "identity",
    "square",
    "cosh",
    "sinh",
    "exp",
    "tanh",
    "sech",
    "sin",
    "cos",
    "tan",
)

SPECIAL_MOTIF_BASE_POOL = (
    "JacobiCN",
    "JacobiSN",
    "JacobiDN",
    "sech_pow2",
    "tanh_pow2",
    "JacobiCN_pow2",
)

MOTIF_TERMINAL_POOL = (
    "exp",
    "tanh",
    "sech",
    "JacobiCN",
    "JacobiSN",
    "JacobiDN",
    "identity",
    "square",
    "cosh",
    "sinh",
    "sech_pow2",
    "tanh_pow2",
    "JacobiCN_pow2",
    "sin",
    "cos",
    "tan",
    # "log",
)


@dataclass(frozen=True)
class CommonPoolConfig:
    phase_counts: tuple[int, ...] = (3, 2)
    max_candidates: int | None = None
    include_seeds: bool = True
    include_motifs: bool = True
    include_template_derivatives: bool = True
    derivative_count_per_template: int = 2
    seed: int = 0


def _dedupe(candidates: list[NetworkIR]) -> list[NetworkIR]:
    seen: set[str] = set()
    result: list[NetworkIR] = []
    for ir in candidates:
        try:
            signature = ir.signature()
        except Exception:
            signature = ir.ir_id
        if signature in seen:
            continue
        seen.add(signature)
        result.append(ir)
    return result


def _make_phases(phase_count: int) -> NetworkIR:
    ir = NetworkIR(ir_id=f"grammar_phases_{phase_count}")
    for index in range(1, phase_count + 1):
        ir.add_phase(f"p{index}")
    return ir


def _build_motif(
    phase_count: int,
    source_activations: tuple[str, ...],
    terminal: str,
) -> NetworkIR | None:
    if len(source_activations) < 1 or len(source_activations) > phase_count:
        return None

    ir = _make_phases(phase_count)
    phase_ids = [f"p{index}" for index in range(1, phase_count + 1)]
    source_ids: list[str] = []
    for index, activation in enumerate(source_activations):
        node_id = f"g{index}"
        ir.add_compute(node_id, activation, [phase_ids[index]], bias=0)
        edge_key = (phase_ids[index], node_id)
        ir.edges[edge_key] = Edge(
            edge_id=ir.edges[edge_key].edge_id,
            source=edge_key[0],
            target=edge_key[1],
            weight=1,
        )
        source_ids.append(node_id)

    terminal_id = "terminal"
    if terminal == "product":
        ir.add_product(terminal_id, source_ids)
    else:
        ir.add_compute(
            terminal_id,
            terminal,
            source_ids,
            bias=0 if terminal == "exp" else None,
        )

    output_sources = list(source_ids) + [terminal_id]
    ir.set_linear_output(output_sources)
    ir.metadata.update(
        {
            "source_type": "common_grammar_pool",
            "generation_rule": "two_layer_activation_motif",
            "phase_count": phase_count,
            "source_activations": list(source_activations),
            "terminal": terminal,
            "canonicalization": [
                "source_single_edge_weight=1",
                "source_node_bias=0",
            ] + (["terminal_exp_bias=0"] if terminal == "exp" else []),
        }
    )
    ir.validate()
    return ir


def _iter_motifs() -> list[NetworkIR]:
    candidates: list[NetworkIR] = []

    for phase_count in (3, 2):
        max_sources = phase_count
        # Elementary base combinations first.  The first size-three block for
        # three phases contains identity + square + cosh fed into exp, which is
        # the graph form of the published CH ansatz structure.
        for source_count in range(max_sources, 0, -1):
            for source_activations in itertools.combinations_with_replacement(
                PRIMARY_MOTIF_BASE_POOL, source_count
            ):
                for terminal in MOTIF_TERMINAL_POOL:
                    ir = _build_motif(phase_count, source_activations, terminal)
                    if ir is not None:
                        candidates.append(ir)
                if phase_count == 3 and source_count == 2:
                    ir = _build_motif(phase_count, source_activations, "product")
                    if ir is not None:
                        candidates.append(ir)

        # Jacobi and squared bases as single inputs, then mixed with one
        # elementary base.  This keeps the pool broad without exploding.
        for special in SPECIAL_MOTIF_BASE_POOL:
            for terminal in MOTIF_TERMINAL_POOL:
                ir = _build_motif(phase_count, (special,), terminal)
                if ir is not None:
                    candidates.append(ir)
            for elementary in PRIMARY_MOTIF_BASE_POOL:
                ir = _build_motif(phase_count, (elementary, special), terminal="exp")
                if ir is not None:
                    candidates.append(ir)
                ir = _build_motif(phase_count, (elementary, special), terminal="JacobiCN")
                if ir is not None:
                    candidates.append(ir)

    return _dedupe(candidates)


def _seed_candidates() -> list[NetworkIR]:
    seeds: list[NetworkIR] = []
    for name in sorted(paper_templates()):
        seeds.append(paper_templates()[name])
    for name in sorted(nontraveling_templates()):
        seeds.append(nontraveling_templates()[name])
    return seeds


def _template_derivatives(config: CommonPoolConfig) -> list[NetworkIR]:
    from sfg.architecture_generator import ArchitectureGenerator, GeneratorConfig

    generator = ArchitectureGenerator(
        GeneratorConfig(
            seed=config.seed,
            min_phases=2,
            max_phases=3,
            max_total_nodes=8,
            max_incoming_edges_per_node=4,
            output_structure="all_hidden_linear",
        )
    )
    derivatives: list[NetworkIR] = []
    for template in _seed_candidates():
        try:
            children = generator.generate_from_template(
                template,
                count=config.derivative_count_per_template,
                seed=config.seed,
            )
        except Exception:
            continue
        derivatives.extend(children)
    return derivatives


def generate_common_candidates(
    config: CommonPoolConfig | None = None,
) -> list[NetworkIR]:
    """Return a bounded, deduplicated common candidate pool."""
    config = config or CommonPoolConfig()
    candidates: list[NetworkIR] = []

    if config.include_seeds:
        candidates.extend(_seed_candidates())

    if config.include_template_derivatives:
        candidates.extend(_template_derivatives(config))

    if config.include_motifs:
        candidates.extend(_iter_motifs())

    candidates = _dedupe(candidates)
    if config.max_candidates is not None:
        candidates = candidates[: config.max_candidates]
    return candidates


__all__ = [
    "COMMON_ACTIVATION_POOL",
    "CommonPoolConfig",
    "generate_common_candidates",
]
