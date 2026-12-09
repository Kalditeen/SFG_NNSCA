#!/usr/bin/env python3
"""Run KdV through the common symbolic candidate pool."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from nnsca_v19_common import run_candidates  # noqa: E402
from pdes.kdv import KDV_RUNTIME  # noqa: E402
from sfg.grammar_pool import CommonPoolConfig, generate_common_candidates  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results" / "kdv_nnsca"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KdV common-pool NNSCA run")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--extract-timeout", type=float, default=40.0)
    parser.add_argument("--solve-timeout", type=float, default=90.0)
    parser.add_argument("--residual-timeout", type=float, default=40.0)
    parser.add_argument("--verify-timeout", type=float, default=40.0)
    parser.add_argument("--max-expression-nodes", type=int, default=12000)
    args = parser.parse_args(argv)

    candidates = generate_common_candidates(
        CommonPoolConfig()
    )
    prepared = KDV_RUNTIME.prepare()
    return run_candidates(
        candidates=candidates,
        residual_fn=prepared.residual_fn,
        pde_equation=KDV_RUNTIME.equation,
        results_root=RESULTS_ROOT,
        argv=[] if argv is None else list(argv),
        max_candidates=args.max_candidates,
        extract_timeout=args.extract_timeout,
        solve_timeout=args.solve_timeout,
        residual_timeout=args.residual_timeout,
        verify_timeout=args.verify_timeout,
        max_expression_nodes=args.max_expression_nodes,
        report_title="KdV NNSCA common-pool report",
        report_filename="v19_report.md",
        generation_method="common_grammar_pool",
        category="common_pool",
        extra_unknowns=prepared.unknown_symbols,
        pde_parameters=prepared.to_dict(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
