#!/usr/bin/env python3
"""Run V19 three-node interaction candidates through the Gardner solver."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from nnsca_v19_common import run_candidates  # noqa: E402
from pdes.gardner import gardner_residual  # noqa: E402
from sfg.nnsca_cascade import triple_interaction_candidates  # noqa: E402

GARDNER_EQUATION = "u_t + u*u_x + u**2*u_x + u_xxx = 0"
RESULTS_ROOT = REPO_ROOT / "results" / "gardner_nnsca_triple_interaction"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V19 three-node interaction run")
    parser.add_argument("--max-candidates", type=int, default=30)
    parser.add_argument("--extract-timeout", type=float, default=40.0)
    parser.add_argument("--solve-timeout", type=float, default=90.0)
    parser.add_argument("--residual-timeout", type=float, default=40.0)
    parser.add_argument("--verify-timeout", type=float, default=40.0)
    parser.add_argument("--max-expression-nodes", type=int, default=12000)
    args = parser.parse_args(argv)

    candidates = triple_interaction_candidates()
    return run_candidates(
        candidates=candidates,
        residual_fn=gardner_residual,
        pde_equation=GARDNER_EQUATION,
        results_root=RESULTS_ROOT,
        argv=[] if argv is None else list(argv),
        max_candidates=args.max_candidates,
        extract_timeout=args.extract_timeout,
        solve_timeout=args.solve_timeout,
        residual_timeout=args.residual_timeout,
        verify_timeout=args.verify_timeout,
        max_expression_nodes=args.max_expression_nodes,
        report_title="Gardner three-node interaction V19 report",
        report_filename="v19_report.md",
        generation_method="v19_three_node_interaction",
        category="nnsca_triple_interaction",
    )


if __name__ == "__main__":
    raise SystemExit(main())
