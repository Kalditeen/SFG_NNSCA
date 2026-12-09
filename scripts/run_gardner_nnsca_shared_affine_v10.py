#!/usr/bin/env python3
"""Run the V10 shared-affine two-node Gardner candidates through NNSCA.

The nine deterministic candidates are compiled from ``NetworkIR`` by the real
``AnsatzCompiler`` and solved by ``Stage2Adapter`` + ``AutomaticSolver``.  A
branch is exact only when the raw Gardner residual is symbolically certified
zero and the branch depends on x and t.  No parameter value is hardcoded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PDES_DIR = REPO_ROOT / "scripts" / "pdes"
for entry in (SRC_DIR, PDES_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from nnsca.adapter import Stage2Adapter  # noqa: E402
from nnsca.compiler.ansatz_compiler import AnsatzCompiler  # noqa: E402
from nnsca.search.automatic_solver import AutomaticSolver, AutomaticSolverConfig  # noqa: E402
from pdes.gardner import gardner_residual  # noqa: E402
from sfg.candidate_manager import CandidateManager  # noqa: E402
from sfg.nnsca_shared_affine import gardner_nnsca_shared_affine_candidates  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results" / "gardner_nnsca_shared_affine"


def _classification(branch: dict) -> str:
    """Classify one exact branch with a V10-specific vocabulary."""
    effective = branch.get("effective_analysis") or {}
    classification = effective.get("classification", "UNKNOWN")
    if classification == "EXACT_NONDEGENERATE_MULTI_NODE":
        return "EXACT_TWO_NODE_NONDEGENERATE"
    if classification == "EXACT_DEGENERATE_MULTI_NODE":
        return "EXACT_TWO_NODE_EQUIVALENT"
    if classification == "EXACT_SINGLE_NODE":
        return "DEGENERATE_SINGLE_NODE"
    if classification == "EXACT_TRIVIAL":
        return "TRIVIAL"
    return "UNKNOWN"


def _write_v10_report(run_dir: Path, run_data: dict, elapsed: float) -> None:
    results = run_data["results"]
    exact = run_data["exact_solutions"]
    lines = [
        "# Gardner shared-affine NNSCA V10 report",
        "",
        f"- elapsed seconds: {round(elapsed, 3)}",
        f"- candidates: {len(results)}",
        f"- exact candidates: {run_data['statistics'].get('exact_candidates')}",
        f"- exact branches: {len(exact)}",
        "",
        "## Coverage",
        "",
        "| candidate | status | exact branches | degeneracy |",
        "|---|---:|---:|---|",
    ]
    for result in results:
        lines.append(
            f"| {result['candidate_id']} | {result['status']} "
            f"| {len(result.get('exact_solutions', []))} "
            f"| {result.get('degeneracy_status', 'UNKNOWN')} |"
        )

    lines.extend(["", "## Genuine shared-affine multi-node branches", ""])
    found = False
    by_kind: dict[str, int] = {}
    for result in results:
        for branch in result.get("exact_solutions", []):
            kind = _classification(branch)
            by_kind[kind] = by_kind.get(kind, 0) + 1
            if kind != "EXACT_TWO_NODE_NONDEGENERATE":
                continue
            found = True
            lines.append(f"- candidate: {result['candidate_id']}")
            lines.append(f"  - expression: {branch['expression']}")
            lines.append(f"  - constraints: {branch['constraints']}")
    if not found:
        lines.append("_none_")

    lines.extend(["", "## Branch classification", ""])
    for kind in sorted(by_kind):
        lines.append(f"- {kind}: {by_kind[kind]}")

    lines.extend(["", "## Timeout and failure records", ""])
    failure_statuses = {"SOLVER_TIMEOUT", "RESIDUAL_FAILED", "CONSTRAINT_FAILED", "COMPILE_FAILED", "VERIFICATION_FAILED"}
    failures = [r for r in results if r["status"] in failure_statuses]
    if failures:
        for result in failures:
            reason = result.get('failure_reason')
            if result["status"] == "VERIFICATION_FAILED":
                reason = "solver returned only x,t-independent branches; no nontrivial solution"
            lines.append(f"- {result['candidate_id']}: {result['status']}: {reason}")
    else:
        lines.append("_none_")

    (run_dir / "v10_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V10 shared-affine Gardner NNSCA run")
    parser.add_argument("--solve-timeout", type=float, default=120.0)
    parser.add_argument("--extract-timeout", type=float, default=60.0)
    parser.add_argument("--verify-timeout", type=float, default=60.0)
    args = parser.parse_args(argv)

    manager = CandidateManager(compiler=AnsatzCompiler())
    for ir in gardner_nnsca_shared_affine_candidates():
        manager.register(
            ir,
            generation_method="shared_affine_deterministic",
            source_type="generated",
            category="shared_affine",
            random_seed=0,
        )
    manager.compile_all()
    if any(record.compile_status != "SUCCESS" for record in manager.records):
        for record in manager.records:
            if record.compile_status != "SUCCESS":
                print(f"compile failed for {record.candidate_id}: {record.compile_error}")
        return 1

    config = AutomaticSolverConfig(
        full_verification=True,
        allow_complex=True,
        extract_timeout=args.extract_timeout,
        solve_timeout=args.solve_timeout,
        residual_timeout=args.verify_timeout,
        verify_timeout=args.verify_timeout,
        max_expression_nodes=20000,
    )
    solver = AutomaticSolver(stage2=Stage2Adapter(), compiler=AnsatzCompiler())

    started = time.time()
    run_data = solver.run(manager, config)
    elapsed = time.time() - started

    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = AutomaticSolver.save_run(run_data, config, RESULTS_ROOT, run_id=stamp)
    _write_v10_report(run_dir, run_data, elapsed)

    summary = {
        "candidates": len(run_data["results"]),
        "exact_candidates": run_data["statistics"]["exact_candidates"],
        "exact_branches": run_data["statistics"]["exact_branches"],
        "status_counts": run_data["statistics"]["status_counts"],
        "degeneracy_counts": run_data["statistics"]["degeneracy_counts"],
        "elapsed_seconds": round(elapsed, 3),
        "results_dir": str(run_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
