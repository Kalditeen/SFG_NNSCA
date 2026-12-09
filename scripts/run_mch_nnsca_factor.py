#!/usr/bin/env python3
"""mCH entry point for the LLM factorization runner."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_gardner_nnsca_factor import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main(["--pde", "mch", "--num-attempts", "0"] + sys.argv[1:]))
