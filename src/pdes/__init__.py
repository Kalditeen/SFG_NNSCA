"""PDE specifications for the generic SFG-NNSCA solver."""

from .models import PDESpec
from .runtime import PDERuntime, PreparedPDE

__all__ = ["PDESpec", "PDERuntime", "PreparedPDE"]
