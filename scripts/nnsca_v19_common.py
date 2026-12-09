"""Shared helpers for V19 CH/KdV and triple-interaction runners."""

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


def _load_v13_helpers():
    spec = importlib.util.spec_from_file_location(
        "v13_runner", REPO_ROOT / "scripts" / "run_gardner_nnsca_cascade_v13.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V13 = _load_v13_helpers()

def _common_pool_selection(candidates: list, limit: int) -> list:
    """Select ``limit`` records while covering structural motif families."""
    by_key: dict[tuple, list] = {}
    for candidate in candidates:
        ir = candidate.network_ir
        metadata = ir.metadata
        if metadata.get("widths"):
            key = ("widths", tuple(metadata["widths"]))
        elif metadata.get("generation_rule") == "two_layer_activation_motif":
            key = (
                "motif",
                metadata.get("phase_count"),
                metadata.get("terminal"),
                tuple(metadata.get("source_activations", [])),
            )
        else:
            key = (
                "other",
                metadata.get("source")
                or metadata.get("generation_rule")
                or metadata.get("structure_tag")
                or ir.ir_id,
            )
        by_key.setdefault(key, []).append(candidate)

    groups = list(by_key.values())
    selected: list = []
    index = 0
    while len(selected) < limit and groups:
        group = groups[index % len(groups)]
        if group:
            selected.append(group.pop(0))
        index += 1
        if all(not group for group in groups):
            break
    return selected


def _write_artifacts(
    out_dir: Path,
    config: dict,
    run_data: dict,
    not_run: list[dict],
    elapsed: float,
    complex_discarded: int,
    report_title: str,
    report_filename: str,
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
    V13.write_exact_solutions_txt(out_dir / "exact_solutions.txt", run_data, V13._branch_shape)

    statistics = dict(run_data["statistics"])
    statistics["not_run"] = len(not_run)
    statistics["generated_candidates"] = len(results)
    statistics["complex_discarded"] = complex_discarded
    (out_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        f"# {report_title}",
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
        shape = V13._branch_shape(branch)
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

    (out_dir / report_filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_candidates(
    *,
    candidates,
    residual_fn,
    pde_equation: str,
    results_root: Path,
    argv: list[str],
    max_candidates: int | None,
    extract_timeout: float,
    solve_timeout: float,
    residual_timeout: float,
    verify_timeout: float,
    max_expression_nodes: int,
    report_title: str,
    report_filename: str,
    generation_method: str,
    category: str,
    extra_unknowns: list | None = None,
    pde_parameters: dict | None = None,
) -> int:
    compiler = AnsatzCompiler()
    manager = CandidateManager(compiler=compiler)
    for candidate in candidates:
        manager.register(
            candidate,
            generation_method=generation_method,
            source_type="generated",
            category=category,
            random_seed=0,
        )
    manager.compile_all()
    failed = [record for record in manager.unique_records() if record.compile_status != "SUCCESS"]
    if failed:
        for record in failed:
            print(f"compile failed for {record.candidate_id}: {record.compile_error}")
        return 1

    unique_records = manager.unique_records()
    selected_ids = None
    if max_candidates is not None:
        selected_records = _common_pool_selection(unique_records, max_candidates)
        selected_ids = [record.candidate_id for record in selected_records]

    config = AutomaticSolverConfig(
        full_verification=True,
        allow_complex=False,
        residual_fn=residual_fn,
        pde_equation=pde_equation,
        extract_timeout=extract_timeout,
        solve_timeout=solve_timeout,
        residual_timeout=residual_timeout,
        verify_timeout=verify_timeout,
        max_expression_nodes=max_expression_nodes,
        candidate_ids=tuple(selected_ids) if selected_ids is not None else (),
        extra_unknowns=tuple(extra_unknowns or ()),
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
    out_dir = results_root / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "argv": list(sys.argv[1:]) if argv is None else list(argv),
        "timestamp": stamp,
        "python_version": sys.version.split()[0],
        "sympy_version": __import__("sympy").__version__,
        "max_candidates": max_candidates,
        "generated_candidates": len(candidates),
        "processed_candidates": len(run_data["results"]),
        "not_run": len(not_run),
        "complex_discarded": complex_discarded,
        "timeouts": {
            "extract": extract_timeout,
            "solve": solve_timeout,
            "residual": residual_timeout,
            "verify": verify_timeout,
        },
        "pde": pde_equation,
        "extra_unknowns": [str(symbol) for symbol in (extra_unknowns or [])],
        "pde_parameters": dict(pde_parameters or {}),
    }
    _write_artifacts(
        out_dir,
        run_config,
        run_data,
        not_run,
        elapsed,
        complex_discarded,
        report_title,
        report_filename,
    )

    print(json.dumps(run_data["statistics"], indent=2, ensure_ascii=False))
    print(f"results written to {out_dir}")
    return 0
