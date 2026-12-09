"""Runtime PDE configuration for parameterized symbolic solving.

A PDE entry declares which residual parameters are explicit values and which
should be treated as unknown symbols.  The prepared runtime binds those values
into a single-argument residual callable so the existing solver interface does
not need to know the parameter names.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable, Mapping

import sympy as sp


@dataclass(frozen=True)
class PDERuntime:
    name: str
    residual: Callable[..., sp.Expr]
    equation: str
    parameters: Mapping[str, sp.Basic | None]

    def prepare(self) -> "PreparedPDE":
        kwargs: dict[str, sp.Basic] = {}
        unknown_symbols: list[sp.Symbol] = []
        fixed_parameters: dict[str, sp.Basic] = {}

        for name, value in self.parameters.items():
            if value is None:
                symbol = sp.Symbol(name, real=True)
                kwargs[name] = symbol
                unknown_symbols.append(symbol)
            else:
                kwargs[name] = value
                fixed_parameters[name] = value

        residual_fn = partial(self.residual, **kwargs)
        return PreparedPDE(
            name=self.name,
            equation=self.equation,
            residual_fn=residual_fn,
            unknown_symbols=unknown_symbols,
            fixed_parameters=fixed_parameters,
        )


@dataclass(frozen=True)
class PreparedPDE:
    name: str
    equation: str
    residual_fn: Callable[[sp.Expr], sp.Expr]
    unknown_symbols: list[sp.Symbol]
    fixed_parameters: dict[str, sp.Basic]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "equation": self.equation,
            "unknown_symbols": [str(symbol) for symbol in self.unknown_symbols],
            "fixed_parameters": {
                str(name): str(value) for name, value in self.fixed_parameters.items()
            },
        }


__all__ = ["PDERuntime", "PreparedPDE"]
