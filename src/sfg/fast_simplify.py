"""Fast simplification helpers with optional SymPy-compatible backends.

``symox`` is a Rust-backed, SymPy-API-compatible accelerator.  ``simplipy``
provides a rule-based engine whose infix grammar is much smaller than SymPy's
full expression language, so it is used only as a zero-certificate oracle and
every result is converted back to SymPy and re-checked.

Both backends are optional.  Importing this module never makes the main SymPy
path fail, and every helper falls back to SymPy when an accelerator is missing
or cannot represent the input.
"""

from __future__ import annotations

import json
import subprocess
import sys
import sympy as sp

from sigs.jacobi import SYMPY_LOCALS

try:
    import symox
except Exception:  # noqa: BLE001 - optional dependency
    symox = None

try:
    import simplipy
except Exception:  # noqa: BLE001 - optional dependency
    simplipy = None

_simplipy_engine = None
_simplipy_attempted = False


def _to_sympy(value, source_expr=None):
    """Convert an accelerator result back to a SymPy expression."""
    if value is None:
        return None
    if isinstance(value, sp.Basic):
        return value
    locals_map = dict(SYMPY_LOCALS)
    if source_expr is not None:
        for symbol in source_expr.free_symbols:
            locals_map[symbol.name] = symbol
    try:
        return sp.sympify(str(value), locals=locals_map)
    except Exception:  # noqa: BLE001
        return None


def fast_expand(expr: sp.Expr) -> sp.Expr:
    if symox is None:
        return sp.expand(expr)
    try:
        result = symox.expand(expr)
        converted = _to_sympy(result, expr)
        return converted if converted is not None else sp.expand(expr)
    except Exception:  # noqa: BLE001
        return sp.expand(expr)


def fast_together(expr: sp.Expr) -> sp.Expr:
    if symox is None:
        return sp.together(expr)
    try:
        result = symox.together(expr)
        converted = _to_sympy(result, expr)
        return converted if converted is not None else sp.together(expr)
    except Exception:  # noqa: BLE001
        return sp.together(expr)


def fast_factor_terms(expr: sp.Expr) -> sp.Expr:
    if symox is None:
        return sp.factor_terms(expr)
    try:
        result = symox.factor_terms(expr)
        converted = _to_sympy(result, expr)
        return converted if converted is not None else sp.factor_terms(expr)
    except Exception:  # noqa: BLE001
        return sp.factor_terms(expr)


def fast_cancel(expr: sp.Expr) -> sp.Expr:
    if symox is None:
        return sp.cancel(expr)
    try:
        result = symox.cancel(expr)
        converted = _to_sympy(result, expr)
        return converted if converted is not None else sp.cancel(expr)
    except Exception:  # noqa: BLE001
        return sp.cancel(expr)


def fast_simplify(expr: sp.Expr) -> sp.Expr:
    """Simplify with symox and return SymPy output, falling back to SymPy."""
    if symox is None:
        return sp.simplify(expr)
    try:
        result = symox.simplify(expr)
        converted = _to_sympy(result, expr)
        return converted if converted is not None else sp.simplify(expr)
    except Exception:  # noqa: BLE001
        return sp.simplify(expr)


def _normalise_solve_dicts(result):
    if result is None:
        return []
    if isinstance(result, dict):
        return [result]
    return [item for item in result if isinstance(item, dict)]


_SYMOX_SOLVE_WORKER = r'''
import json
import sys
import sympy as sp
import symox

def main():
    payload = json.loads(sys.stdin.read())
    equations = [sp.sympify(s) for s in payload["equations"]]
    unknowns = [sp.sympify(s) for s in payload["unknowns"]]
    raw = symox.solve(equations, unknowns, dict=True, simplify=False)
    if raw is None:
        raw = []
    if isinstance(raw, dict):
        raw = [raw]
    items = []
    for solution in raw:
        item = {}
        for key, value in solution.items():
            item[str(key)] = sp.sstr(sp.sympify(str(value)))
        items.append(item)
    sys.stdout.write(json.dumps(items))

if __name__ == "__main__":
    main()
'''


def _solve_symox_subprocess(equations, unknowns, timeout):
    """Run symox.solve in a child process with a hard wall-clock timeout."""
    payload = {
        "equations": [sp.srepr(eq) for eq in equations],
        "unknowns": [sp.srepr(symbol) for symbol in unknowns],
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SYMOX_SOLVE_WORKER],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:  # noqa: BLE001
        return None
    if proc.returncode != 0:
        return None
    try:
        raw_items = json.loads(proc.stdout)
    except Exception:  # noqa: BLE001
        return None
    source = sp.Tuple(*equations)
    unknown_by_name = {symbol.name: symbol for symbol in unknowns}
    converted = []
    for item in raw_items:
        if not isinstance(item, dict):
            return None
        mapped = {}
        for key, value_repr in item.items():
            target = unknown_by_name.get(key)
            if target is None:
                return None
            sympy_value = _to_sympy(value_repr, source)
            if sympy_value is None:
                return None
            mapped[target] = sympy_value
        converted.append(mapped)
    return converted if converted else None


def fast_solve(equations, unknowns, symox_timeout: float = 15.0):
    """Solve with symox in a bounded child process, then SymPy fallback."""
    def _sympy_solve():
        return _normalise_solve_dicts(sp.solve(equations, unknowns, dict=True, simplify=False))
    if symox is None:
        return _sympy_solve()
    converted = _solve_symox_subprocess(equations, unknowns, symox_timeout)
    return converted if converted is not None else _sympy_solve()


def _get_simplipy_engine():
    global _simplipy_engine, _simplipy_attempted
    if _simplipy_attempted:
        return _simplipy_engine
    _simplipy_attempted = True
    if simplipy is None:
        return None
    try:
        # install=False avoids downloading assets at import time.  If the user
        # has already installed the default engine it will be found locally.
        _simplipy_engine = simplipy.SimpliPyEngine.load(install=False)
    except Exception:  # noqa: BLE001
        _simplipy_engine = None
    return _simplipy_engine


def preload_simplipy_engine():
    """Load the SimpliPy engine once in the parent process."""
    engine = _get_simplipy_engine()
    if engine is None:
        print("simplipy: engine unavailable; fallback paths will be skipped", flush=True)
    else:
        print("simplipy: engine preloaded", flush=True)
    return engine


def simplipy_simplify(expr: sp.Expr) -> sp.Expr | None:
    """Return a SymPy expression simplified by SimpliPy, or ``None``."""
    engine = _get_simplipy_engine()
    if engine is None:
        return None
    try:
        raw = engine.simplify(sp.sstr(expr))
        converted = _to_sympy(raw, expr)
        return converted if converted is not None else None
    except Exception:  # noqa: BLE001
        return None


def simplipy_normalise_equations(equations):
    """Return a provably-equivalent, deduplicated equation list."""
    normalised = []
    seen = set()
    for equation in equations:
        simplified = simplipy_simplify(equation)
        if simplified is None:
            simplified = equation
        else:
            try:
                if sp.expand(sp.together(simplified - equation)) != 0:
                    simplified = equation
            except Exception:  # noqa: BLE001
                simplified = equation
        try:
            simplified = fast_expand(fast_together(simplified))
        except Exception:  # noqa: BLE001
            pass
        if simplified == 0:
            continue
        key = sp.srepr(simplified)
        if key in seen:
            continue
        seen.add(key)
        normalised.append(simplified)
    return normalised


__all__ = [
    "fast_cancel",
    "fast_expand",
    "fast_factor_terms",
    "fast_simplify",
    "fast_together",
    "simplipy_simplify",
    "fast_solve",
    "simplipy_normalise_equations",
    "preload_simplipy_engine",
]
