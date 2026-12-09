#!/usr/bin/env python3
"""DP entry point for the LLM factorization runner."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_gardner_nnsca_factor import main  # noqa: E402


if __name__ == "__main__":
    dp_defaults = [
        "--pde", "dp",
        "--num-attempts", "0",
        "--candidate-source", "common",
        "--extract-timeout", "1200",
        "--solve-timeout", "1800",
        "--residual-timeout", "1200",
        "--workers", "16",
    ]
    raise SystemExit(main(dp_defaults + sys.argv[1:]))
