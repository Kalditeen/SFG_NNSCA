#!/usr/bin/env python3
"""Run V14 Gardner cascade candidates with composition and product interactions.

Candidates come from :func:`sfg.nnsca_cascade.cascade_candidates_v14` and are
solved through CandidateManager -> AnsatzCompiler -> Stage2Adapter ->
AutomaticSolver -> gardner_residual.  Success is defined exclusively by the
raw Gardner residual being symbolically certified zero.
"""

from __future__ import annotations

import argparse
import importlib.util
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
from sfg.candidate_manager import CandidateManager  # noqa: E402
from sfg.nnsca_cascade import cascade_candidates_v14  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results" / "gardner_nnsca_cascade"


def _load_v13_helpers():
    spec = importlib.util.spec_from_file_location(
        "v13_runner", REPO_ROOT / "scripts" / "run_gardner_nnsca_cascade_v13.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V13 = _load_v13_helpers()


def _v14_branch_shape(branch: dict) -> str:
    constraints = branch.get("constraints") or {}
    if any(str(constraints.get(key)) == "0" for key in ("m_h1_0", "m_h1_1")):
        return "PRODUCT_REDUCES_TO_SINGLE_NODE"
    return V13._branch_shape(branch)


def _write_artifacts(
    out_dir: Path,
    config: dict,
    run_data: dict,
    not_run: list[dict],
    elapsed: float,
    complex_discarded: int,
) -> None:
    results = list(run_data["results"]) + not_run
    exact = run_data["exact_solutions"]

    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "candidate_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "exact_solutions.json").write_text(
        json.dumps(exact, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    V13.write_exact_solutions_txt(out_dir / "exact_solutions.txt", run_data, _v14_branch_shape)

    statistics = dict(run_data["statistics"])
    statistics["not_run"] = len(not_run)
    statistics["generated_candidates"] = len(results)
    statistics["complex_discarded"] = complex_discarded
    (out_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Gardner NNSCA cascade V14 report",
        "",
        f"- elapsed seconds: {round(elapsed, 3)}",
        f"- generated candidates: {len(results)}",
        f"- processed candidates: {len(run_data['results'])}",
        f"- not run: {len(not_run)}",
        f"- exact candidates: {statistics.get('exact_candidates')}",
        f"- exact branches: {len(exact)}",
        f"- complex discarded: {complex_discarded}",
        "",
        "## Coverage by width",
        "",
        "| widths | processed | exact candidates | exact branches | timeouts | failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    by_width: dict[tuple[int, ...], dict[str, int]] = {}
    for result in run_data["results"]:
        widths = tuple(result.get("network_ir", {}).get("metadata", {}).get("widths", []))
        row = by_width.setdefault(
            widths,
            {"processed": 0, "exact": 0, "branches": 0, "timeouts": 0, "failures": 0},
        )
        row["processed"] += 1
        if result.get("exact_solutions"):
            row["exact"] += 1
        if result.get("status") == "SOLVER_TIMEOUT":
            row["timeouts"] += 1
        if result.get("status") in {
            "RESIDUAL_FAILED",
            "CONSTRAINT_FAILED",
            "COMPILE_FAILED",
            "VERIFICATION_FAILED",
        }:
            row["failures"] += 1
        row["branches"] += len(result.get("exact_solutions", []))
    for widths in sorted(by_width, key=lambda item: (len(item), item)):
        row = by_width[widths]
        lines.append(
            f"| {list(widths)} | {row['processed']} | {row['exact']} "
            f"| {row['branches']} | {row['timeouts']} | {row['failures']} |"
        )

    lines.extend(["", "## Exact branches", ""])
    for branch in exact:
        shape = _v14_branch_shape(branch)
        lines.append(f"- {branch.get('candidate_id')}: {shape}")
        lines.append(f"  - expression: {branch.get('expression')}")
        lines.append(f"  - constraints: {branch.get('constraints')}")
    if not exact:
        lines.append("_none_")

    lines.extend(["", "## Timeout and failure records", ""])
    failures = [
        result
        for result in run_data["results"]
        if result["status"]
        in {
            "SOLVER_TIMEOUT",
            "RESIDUAL_FAILED",
            "CONSTRAINT_FAILED",
            "COMPILE_FAILED",
            "VERIFICATION_FAILED",
        }
    ]
    if failures:
        for result in failures:
            lines.append(
                f"- {result['candidate_id']}: {result['status']}: "
                f"{result.get('failure_reason')}"
            )
    else:
        lines.append("_none_")

    lines.extend(["", "## Not-run candidates", ""])
    if not_run:
        for item in not_run:
            lines.append(f"- {item['candidate_id']}: NOT_RUN")
    else:
        lines.append("_none_")

    lines.extend(["", "## Conclusion", ""])
    genuine = [branch for branch in exact if _v14_branch_shape(branch) == "MULTILAYER_NONDEGENERATE"]
    if genuine:
        lines.append(f"{len(genuine)} genuinely non-degenerate multi-node branch(es) found.")
    else:
        lines.append("No genuinely non-degenerate multi-node/multilayer exact branch found; all exact branches reduce to single-node Jacobi solutions.")

    (out_dir / "v14_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V14 NNSCA cascade run")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--extract-timeout", type=float, default=40.0)
    parser.add_argument("--solve-timeout", type=float, default=90.0)
    parser.add_argument("--residual-timeout", type=float, default=40.0)
    parser.add_argument("--verify-timeout", type=float, default=40.0)
    parser.add_argument("--max-expression-nodes", type=int, default=12000)
    args = parser.parse_args(argv)

    candidates = cascade_candidates_v14()

    compiler = AnsatzCompiler()
    manager = CandidateManager(compiler=compiler)
    for candidate in candidates:
        manager.register(
            candidate,
            generation_method="v14_composition_product",
            source_type="generated",
            category="nnsca_cascade",
            random_seed=0,
        )
    manager.compile_all()
    failed = [record for record in manager.unique_records() if record.compile_status != "SUCCESS"]
    if failed:
        for record in failed:
            print(f"compile failed for {record.candidate_id}: {record.compile_error}")
        return 1

    unique_records = manager.unique_records()
    if args.max_candidates is not None:
        selected_records = V13._round_robin_selection(unique_records, args.max_candidates)
        selected_ids = [record.candidate_id for record in selected_records]
    else:
        selected_ids = None

    config = AutomaticSolverConfig(
        full_verification=True,
        allow_complex=False,
        extract_timeout=args.extract_timeout,
        solve_timeout=args.solve_timeout,
        residual_timeout=args.residual_timeout,
        verify_timeout=args.verify_timeout,
        max_expression_nodes=args.max_expression_nodes,
        candidate_ids=tuple(selected_ids) if selected_ids is not None else (),
    )
    solver = AutomaticSolver(stage2=Stage2Adapter(), compiler=compiler)

    started = time.time()
    run_data = solver.run(manager, config)
    run_data, complex_discarded = V13.filter_complex_exact_solutions(run_data)
    elapsed = time.time() - started

    processed_ids = {result["candidate_id"] for result in run_data["results"]}
    not_run = []
    for record in manager.unique_records():
        if record.candidate_id not in processed_ids:
            candidate = record.network_ir
            not_run.append(
                {
                    "candidate_id": record.candidate_id,
                    "status": "NOT_RUN",
                    "failure_reason": "not processed because the run was bounded",
                    "structure_signature": record.structure_signature,
                    "network_ir": candidate.to_dict(),
                    "expression": None,
                    "unknown_parameters": [str(s) for s in candidate.parameter_symbols()],
                    "parameter_roles": candidate.parameter_roles(),
                    "exact_solutions": [],
                }
            )

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = RESULTS_ROOT / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "argv": list(sys.argv[1:]) if argv is None else list(argv),
        "timestamp": stamp,
        "python_version": sys.version.split()[0],
        "sympy_version": __import__("sympy").__version__,
        "max_candidates": args.max_candidates,
        "generated_candidates": len(candidates),
        "processed_candidates": len(run_data["results"]),
        "not_run": len(not_run),
        "complex_discarded": complex_discarded,
        "timeouts": {
            "extract": args.extract_timeout,
            "solve": args.solve_timeout,
            "residual": args.residual_timeout,
            "verify": args.verify_timeout,
        },
        "pde": "Gardner u_t + u*u_x + u**2*u_x + u_xxx = 0",
    }
    _write_artifacts(out_dir, run_config, run_data, not_run, elapsed, complex_discarded)

    print(json.dumps(run_data["statistics"], indent=2, ensure_ascii=False))
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
