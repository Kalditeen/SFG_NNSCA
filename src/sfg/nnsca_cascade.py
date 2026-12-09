"""Deterministic fully connected NNSCA cascade construction.

Unlike the V10 shared-affine subset, every hidden neuron has its own affine
preactivation and every layer is fully connected to the next.  Jacobi
parameters are node-scoped by default and are shared only when the caller
explicitly supplies ``shared_parameter_scope``.

The compiler currently supports the two Gardner coordinates (x, t) only.
Non-two-input cascades are rejected explicitly instead of being silently
built as zero-input networks.
"""

from __future__ import annotations

import itertools

import sympy as sp

from sfg.activation_registry import activation_by_name
from sfg.network_ir import NetworkIR

GARDNER_INPUT_SYMBOLS = (sp.symbols("x", real=True), sp.symbols("t", real=True))

ACTIVATION_POOL = (
    "sech",
    "tanh",
    "cosh",
    "sinh",
    "cos",
    "sin",
    "exp",
    "JacobiCN",
    "JacobiSN",
    "JacobiDN",
)


def _activation_by_name(name: str):
    try:
        return activation_by_name(name)
    except KeyError as exc:
        raise ValueError(f"unknown activation {name!r}") from exc


def _normalise_activations(widths: tuple[int, ...], activations) -> list[str]:
    hidden_widths = list(widths[1:-1])
    total = sum(hidden_widths)

    if isinstance(activations, str):
        flat = [activations]
    elif len(activations) == len(hidden_widths) and all(
        isinstance(layer, (tuple, list)) for layer in activations
    ):
        flat = [name for layer in activations for name in layer]
    else:
        flat = list(activations)

    if len(flat) == 1:
        flat = flat * total
    if len(flat) != total:
        raise ValueError(
            f"expected {total} activation names for {tuple(widths)}, got {len(flat)}"
        )
    for name in flat:
        _activation_by_name(name)
    return flat


def _identity_phase_weights(
    input_symbols: tuple[sp.Symbol, ...], index: int
) -> tuple[sp.Basic, sp.Basic, sp.Basic]:
    if len(input_symbols) == 2:
        if index == 0:
            return sp.Integer(1), sp.Integer(0), sp.Integer(0)
        return sp.Integer(0), sp.Integer(1), sp.Integer(0)
    # The compiler currently has x/t coordinates only.  Supporting arbitrary
    # input coordinates requires extending PhaseNode and AnsatzCompiler, so
    # reject this case rather than emitting a network that silently drops
    # extra inputs.
    raise ValueError(
        "only two input symbols (x, t) are supported by the Gardner compiler; "
        "arbitrary-coordinate cascades require a compiler extension"
    )


def build_nnsca_cascade(
    widths=(2, 3, 1),
    activations=(),
    input_symbols=GARDNER_INPUT_SYMBOLS,
    shared_parameter_scope=None,
) -> NetworkIR:
    """Build a deterministic fully connected cascade.

    ``widths`` includes input width and output width, so ``(2, 3, 2, 1)`` has
    two hidden layers of width 3 and 2.  ``activations`` may be a single name,
    a flat sequence for every hidden neuron, or one sequence per hidden layer.
    """
    widths = tuple(int(width) for width in widths)
    if len(widths) < 3:
        raise ValueError("widths must include input, at least one hidden layer, and output")
    if widths[-1] != 1:
        raise ValueError("output width must be 1")
    if len(input_symbols) != widths[0]:
        raise ValueError(
            f"widths[0]={widths[0]} but {len(input_symbols)} input symbols were provided"
        )
    if len(input_symbols) != 2:
        raise ValueError(
            "only two input symbols (x, t) are supported by the Gardner compiler; "
            "arbitrary-coordinate cascades require a compiler extension"
        )

    flat_activations = _normalise_activations(widths, activations)
    hidden_widths = widths[1:-1]
    activation_code = "_".join(flat_activations)
    ir_id = f"nnsca_cascade_{'_'.join(map(str, widths))}__{activation_code}"

    ir = NetworkIR(ir_id=ir_id)
    ir.metadata.update(
        {
            "source_type": "nnsca_cascade",
            "generation_rule": "fully_connected_cascade",
            "widths": list(widths),
            "input_symbols": [str(symbol) for symbol in input_symbols],
            "activations": flat_activations,
        }
    )

    phase_ids = [f"p{index}" for index in range(widths[0])]
    for index, phase_id in enumerate(phase_ids):
        x_weight, t_weight, bias = _identity_phase_weights(input_symbols, index)
        ir.add_phase(phase_id, x_weight=x_weight, t_weight=t_weight, bias=bias)

    previous = phase_ids
    activation_index = 0
    layer_nodes: list[list[str]] = []
    for layer_index, width in enumerate(hidden_widths, start=1):
        current: list[str] = []
        for node_index in range(width):
            node_id = f"h{layer_index}_{node_index}"
            activation = flat_activations[activation_index]
            activation_index += 1
            ir.add_compute(node_id, activation, previous)
            current.append(node_id)
        layer_nodes.append(current)
        previous = current

    ir.set_linear_output(previous)
    if shared_parameter_scope is not None:
        ir.special_parameter_scope = dict(shared_parameter_scope)
    ir.validate()
    return ir


def _depth1_candidates(count: int) -> list[NetworkIR]:
    results = []
    for activations in itertools.islice(
        itertools.product(ACTIVATION_POOL, repeat=3), count
    ):
        results.append(build_nnsca_cascade((2, 3, 1), activations))
    return results


def _depth2_candidates(count: int) -> list[NetworkIR]:
    results = []
    for first, second in itertools.islice(
        itertools.product(ACTIVATION_POOL, repeat=2), count
    ):
        activations = ((first, first, first), (second, second))
        results.append(build_nnsca_cascade((2, 3, 2, 1), activations))
    return results


def _depth3_candidates(count: int) -> list[NetworkIR]:
    results = []
    for activation in itertools.islice(ACTIVATION_POOL, count):
        results.append(build_nnsca_cascade((2, 4, 3, 1), activation))
    return results


TWO_LAYER_WIDTHS = ((2, 2, 2, 1), (2, 3, 2, 1))


def _mixed_two_layer_candidates(count_per_width: int) -> list[NetworkIR]:
    """Deterministic two-layer candidates with mixed intra-layer activations."""
    results = []
    for widths in TWO_LAYER_WIDTHS:
        hidden_total = sum(widths[1:-1])
        for activations in itertools.islice(
            itertools.product(ACTIVATION_POOL, repeat=hidden_total), count_per_width
        ):
            results.append(build_nnsca_cascade(widths, activations))
    return results


def cascade_candidates_v13(
    depth1_count: int = 40,
    two_layer_count: int = 40,
    depth3_count: int = 10,
) -> list[NetworkIR]:
    """V13 candidate set: two-layer mixed structures are prioritised."""
    return (
        _depth1_candidates(depth1_count)
        + _mixed_two_layer_candidates(two_layer_count)
        + _depth3_candidates(depth3_count)
    )


def cascade_candidates(
    depth1_count: int = 200,
    depth2_count: int = 30,
    depth3_count: int = 10,
) -> list[NetworkIR]:
    """Return deterministic cascade candidates grouped by depth.

    Ordering is lexicographic in the fixed activation pool, so the list is
    reproducible for every budget.  The three depth groups are concatenated;
    runners that bound the run should append ``NOT_RUN`` for the remaining
    candidates.
    """
    return (
        _depth1_candidates(depth1_count)
        + _depth2_candidates(depth2_count)
        + _depth3_candidates(depth3_count)
    )


def cascade_candidate_names(
    depth1_count: int = 200,
    depth2_count: int = 30,
    depth3_count: int = 10,
) -> list[str]:
    return [
        candidate.ir_id
        for candidate in cascade_candidates(depth1_count, depth2_count, depth3_count)
    ]


JACOBI_POOL = ("JacobiCN", "JacobiSN", "JacobiDN")
ELEMENTARY_POOL = ("sech", "tanh", "cosh", "sinh", "cos", "sin", "exp", "tan")
PRODUCT_POOL = (
    "tanh",
    "tan",
    "sech",
    "sin",
    "cos",
    "cosh",
    "sinh",
    "exp",
    "JacobiCN",
    "JacobiSN",
    "JacobiDN",
)


def _uniform_two_layer(widths, first, second):
    hidden = widths[1:-1]
    if len(hidden) != 2:
        raise ValueError("expected a two-hidden-layer width tuple")
    return ((first,) * hidden[0], (second,) * hidden[1])


def _composition_candidates(count_per_width: int) -> list[NetworkIR]:
    """Explicit (layer1, layer2) pairs with Jacobi in both directions."""
    results = []
    for widths in TWO_LAYER_WIDTHS:
        pairs: list[tuple] = []
        for jacobi in JACOBI_POOL:
            for elementary in ELEMENTARY_POOL:
                pairs.append(_uniform_two_layer(widths, jacobi, elementary))
                pairs.append(_uniform_two_layer(widths, elementary, jacobi))
        for first in JACOBI_POOL:
            for second in JACOBI_POOL:
                pairs.append(_uniform_two_layer(widths, first, second))
        for activations in itertools.islice(iter(pairs), count_per_width):
            results.append(build_nnsca_cascade(widths, activations))
    return results


def build_product_interaction_ir(
    activations: tuple[str, str], shared_jacobi_scope: bool = False
) -> NetworkIR:
    """Build a two-neuron product interaction with independent affine inputs."""
    first, second = activations
    for name in (first, second):
        _activation_by_name(name)
    scope_suffix = "_shared_m" if shared_jacobi_scope else ""
    ir_id = f"nnsca_product_{first}__{second}{scope_suffix}"
    ir = NetworkIR(ir_id=ir_id)
    ir.metadata.update(
        {
            "source_type": "nnsca_product_interaction",
            "generation_rule": "product_interaction",
            "widths": [2, 2, 1],
            "activations": [first, second],
            "shared_jacobi_scope": bool(shared_jacobi_scope),
        }
    )
    ir.add_phase("p0", x_weight=1, t_weight=0, bias=0)
    ir.add_phase("p1", x_weight=0, t_weight=1, bias=0)
    ir.add_compute("h1_0", first, ["p0", "p1"])
    ir.add_compute("h1_1", second, ["p0", "p1"])
    ir.add_product("m1_0", ["h1_0", "h1_1"])
    ir.set_linear_output(["m1_0"])
    if shared_jacobi_scope and first in JACOBI_POOL and second in JACOBI_POOL:
        ir.special_parameter_scope = {"h1_0": "shared", "h1_1": "shared"}
    ir.validate()
    return ir


def _product_candidates() -> list[NetworkIR]:
    results = []
    for pair in itertools.combinations_with_replacement(PRODUCT_POOL, 2):
        results.append(build_product_interaction_ir(pair, shared_jacobi_scope=False))
        if pair[0] in JACOBI_POOL and pair[1] in JACOBI_POOL:
            results.append(build_product_interaction_ir(pair, shared_jacobi_scope=True))
    return results


def cascade_candidates_v14(
    depth1_controls: int = 3,
    composition_count_per_width: int = 57,
    product_count: int | None = None,
) -> list[NetworkIR]:
    """V14 candidates: Jacobi-aware compositions plus product interactions."""
    controls = [build_nnsca_cascade((2, 3, 1), (j, j, j)) for j in JACOBI_POOL[:depth1_controls]]
    products = _product_candidates()
    if product_count is not None:
        products = products[:product_count]
    return controls + _composition_candidates(composition_count_per_width) + products


V19_STRUCTURE_WIDTHS = (
    (2, 3, 1),
    (2, 2, 2, 1),
    (2, 3, 2, 1),
    (2, 3, 2, 1, 1),
)


def build_three_node_interaction_ir(activations: tuple[str, str, str]) -> NetworkIR:
    """Build ``[2,3,1]`` with all single, pair, and triple product outputs."""
    activations = tuple(activations)
    if len(activations) != 3:
        raise ValueError("three-node interaction requires exactly three activations")
    for name in activations:
        _activation_by_name(name)

    suffix = "_".join(activations)
    ir = NetworkIR(ir_id=f"nnsca_triple_interaction_{suffix}")
    ir.metadata.update(
        {
            "source_type": "nnsca_triple_interaction",
            "generation_rule": "three_node_sum_and_products",
            "widths": [2, 3, 1],
            "activations": list(activations),
        }
    )
    ir.add_phase("p0", x_weight=1, t_weight=0, bias=0)
    ir.add_phase("p1", x_weight=0, t_weight=1, bias=0)
    for index, name in enumerate(activations):
        ir.add_compute(f"h1_{index}", name, ["p0", "p1"])

    ir.add_product("m_01", ["h1_0", "h1_1"])
    ir.add_product("m_02", ["h1_0", "h1_2"])
    ir.add_product("m_12", ["h1_1", "h1_2"])
    ir.add_product("m_012", ["h1_0", "h1_1", "h1_2"])
    ir.set_linear_output(
        ["h1_0", "h1_1", "h1_2", "m_01", "m_02", "m_12", "m_012"]
    )
    ir.validate()
    return ir


def triple_interaction_candidates(
    activation_pool: tuple[str, ...] | list[str] = ACTIVATION_POOL,
    max_candidates: int | None = None,
) -> list[NetworkIR]:
    """Return deterministic three-node interaction candidates.

    The output keeps every single-node term, every pair product, and the
    triple product.  A bounded runner can take the first ``max_candidates``
    entries and record the rest as ``NOT_RUN``.
    """
    results = []
    for activations in itertools.combinations_with_replacement(activation_pool, 3):
        results.append(build_three_node_interaction_ir(activations))
        if max_candidates is not None and len(results) >= max_candidates:
            break
    return results


def v19_pde_candidates(
    activation_pool: tuple[str, ...] | list[str],
) -> list[NetworkIR]:
    """Uniform-activation candidates across the four V19 architectures."""
    results = []
    for widths in V19_STRUCTURE_WIDTHS:
        hidden_total = sum(widths[1:-1])
        for activation in activation_pool:
            results.append(build_nnsca_cascade(widths, (activation,) * hidden_total))
    return results


__all__ = [
    "ACTIVATION_POOL",
    "GARDNER_INPUT_SYMBOLS",
    "build_nnsca_cascade",
    "build_product_interaction_ir",
    "build_three_node_interaction_ir",
    "cascade_candidates",
    "cascade_candidate_names",
    "cascade_candidates_v13",
    "cascade_candidates_v14",
    "triple_interaction_candidates",
    "v19_pde_candidates",
    "TWO_LAYER_WIDTHS",
    "V19_STRUCTURE_WIDTHS",
    "JACOBI_POOL",
    "ELEMENTARY_POOL",
    "PRODUCT_POOL",
]
