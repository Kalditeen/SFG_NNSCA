#!/usr/bin/env python3
"""Run Gardner candidates through deterministic + LLM factorization plans.

The deterministic baseline uses the existing fixed-basis coefficient
extractor.  Each LLM plan is executed and validated independently, and every
candidate is accepted only after the raw Gardner residual is certified to be
identically zero.  An unavailable LLM is downgraded to the deterministic
baseline without blocking the run.
"""

from __future__ import annotations
import concurrent.futures

import argparse
import json
import os
import sys
import time
from pathlib import Path

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
PDES_DIR = REPO_ROOT / "scripts" / "pdes"
for entry in (SRC_DIR, PDES_DIR):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import sfg_bbm_21 as sfg  # noqa: E402
from nnsca.compiler.ansatz_compiler import AnsatzCompiler  # noqa: E402
from nnsca.search.factorization_extractor import (  # noqa: E402
    extract_factorization_equations,
    serialize_residual_terms,
)
from nnsca.search.identity_rules import rule_catalog  # noqa: E402
from nnsca.search.llm_factor_client import LLMFactorClient  # noqa: E402
from pdes.ch import CH_RUNTIME  # noqa: E402
from pdes.gardner import GARDNER_RUNTIME, gardner_residual  # noqa: E402
from pdes.kdv import KDV_RUNTIME  # noqa: E402
from pdes.mch import MCH_RUNTIME  # noqa: E402
from pdes.dp import DP_RUNTIME  # noqa: E402
from pdes.kairatx import KAIRATX_RUNTIME  # noqa: E402
from sfg.candidate_manager import CandidateManager  # noqa: E402
from sfg.fast_simplify import fast_expand, preload_simplipy_engine  # noqa: E402
from sfg.nnsca_cascade import build_nnsca_cascade  # noqa: E402
from sfg.grammar_pool import COMMON_ACTIVATION_POOL, CommonPoolConfig, generate_common_candidates  # noqa: E402

RESULTS_ROOT = REPO_ROOT / "results" / "gardner_nnsca_factor"
X, T = sfg.X, sfg.T

PDE_CONFIG = {
    "gardner": {
        "runtime": GARDNER_RUNTIME,
        "equation": "u_t + u*u_x + u**2*u_x + u_xxx = 0",
        "report_title": "Gardner LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "gardner_nnsca_factor",
    },
    "ch": {
        "runtime": CH_RUNTIME,
        "equation": CH_RUNTIME.equation,
        "report_title": "CH LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "ch_nnsca_factor",
    },
    "kdv": {
        "runtime": KDV_RUNTIME,
        "equation": KDV_RUNTIME.equation,
        "report_title": "KdV LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "kdv_nnsca_factor",
    },
    "mch": {
        "runtime": MCH_RUNTIME,
        "equation": MCH_RUNTIME.equation,
        "report_title": "mCH LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "mch_nnsca_factor",
    },
    "dp": {
        "runtime": DP_RUNTIME,
        "equation": DP_RUNTIME.equation,
        "report_title": "DP LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "dp_nnsca_factor",
    },
    "kairatx": {
        "runtime": KAIRATX_RUNTIME,
        "equation": KAIRATX_RUNTIME.equation,
        "report_title": "Kairat-X LLM Factorization Report",
        "results_root": REPO_ROOT / "results" / "kairatx_nnsca_factor",
    },
}


DEFAULT_WIDTHS = ((2, 3, 1), (2, 2, 2, 1), (2, 3, 2, 1))


def _parse_width(value: str) -> tuple[int, ...]:
    widths = tuple(int(part) for part in value.split(",") if part.strip())
    if len(widths) < 3 or widths[0] != 2 or widths[-1] != 1:
        raise ValueError(
            f"width {value!r} must start with input width 2 and end with output width 1"
        )
    return widths


def batch_candidates(widths, activation_pool=COMMON_ACTIVATION_POOL) -> list:
    """Return uniform-activation cascades for every requested width."""
    results = []
    for widths_tuple in widths:
        hidden_total = sum(widths_tuple[1:-1])
        for activation in activation_pool:
            results.append(
                build_nnsca_cascade(widths_tuple, (activation,) * hidden_total)
            )
    return results


def _has_imaginary_value(value: sp.Expr) -> bool:
    if not isinstance(value, sp.Basic):
        value = sp.sympify(value)
    try:
        if value.is_number and sp.im(value) != 0:
            return True
    except Exception:
        pass
    return value.has(sp.I)


def _clean_solution(solution) -> dict[sp.Symbol, sp.Expr]:
    return {
        symbol: value
        for symbol, value in solution.items()
        if symbol.is_Symbol
    }


def _is_x_t_dependent(expression: sp.Expr) -> bool:
    if not ({X, T} & expression.free_symbols):
        return False
    try:
        if fast_expand(sp.diff(expression, X)) == 0 and fast_expand(sp.diff(expression, T)) == 0:
            return False
    except Exception:
        pass
    return True


def _verify_solution_dicts(
    expression: sp.Expr,
    solution_dicts,
    allow_complex: bool = False,
    residual_fn=gardner_residual,
) -> list[tuple[sp.Expr, dict]]:
    """Back-substitute branches and return only raw-PDE-certified ones."""
    verified: list[tuple[sp.Expr, dict]] = []
    seen: set[str] = set()
    for solution in solution_dicts[:600]:
        clean = _clean_solution(solution)
        if not allow_complex and any(_has_imaginary_value(value) for value in clean.values()):
            continue
        try:
            substituted = fast_expand(expression.subs(clean))
        except Exception:
            continue
        if not _is_x_t_dependent(substituted):
            continue
        try:
            residual_sub = fast_expand(residual_fn(substituted))
        except Exception:
            continue
        if not sfg._residual_is_zero(residual_sub):
            continue
        key = sp.srepr(fast_expand(substituted))
        if key in seen:
            continue
        seen.add(key)
        verified.append((
            substituted,
            {
                "expression": sp.sstr(substituted),
                "constraints": {str(key): str(value) for key, value in clean.items()},
                "residual": "0",
            },
        ))
    return verified


def _solve_and_verify(equations, unknowns, expression, solve_timeout: float, residual_fn=gardner_residual):
    """Solve extracted equations and verify every returned branch."""
    raw_solutions, solve_error = sfg._solve_equations(
        equations, unknowns, solve_timeout
    )
    if solve_error is not None:
        return [], raw_solutions, solve_error
    solution_dicts = sfg._sympy_solution_dicts(raw_solutions)
    branches = _verify_solution_dicts(expression, solution_dicts, residual_fn=residual_fn)
    return branches, raw_solutions, None


def _describe_network(record) -> dict:
    """Return a compact but complete NetworkIR description for the LLM."""
    ir = record.network_ir
    return {
        "ir_id": ir.ir_id,
        "metadata": ir.metadata,
        "phases": [phase.to_dict() for phase in ir.phases.values()],
        "nodes": [node.to_dict() for node in ir.nodes.values()],
        "edges": [edge.to_dict() for edge in ir.edges.values()],
        "products": [product.to_dict() for product in ir.products.values()],
        "output_terms": [term.to_dict() for term in ir.output_terms],
        "output_bias": str(ir.output_bias),
        "special_parameter_scope": dict(ir.special_parameter_scope),
    }


def _extract_baseline(residual, extract_timeout: float):
    extraction, extraction_error = sfg._call_with_timeout(
        lambda: sfg._extract_coefficient_equations(residual, X, T),
        extract_timeout,
    )
    if extraction_error is not None or extraction is None:
        return [], [], extraction_error or "extraction returned no result"
    equations, basis, inner_error = extraction
    if inner_error is not None:
        return equations, basis, inner_error
    return equations, basis, None


def _run_llm_attempts(
    expression: sp.Expr,
    residual: sp.Expr,
    unknowns,
    record,
    client: LLMFactorClient,
    num_attempts: int,
    extract_timeout: float,
    solve_timeout: float,
    llm_timeout: float,
    residual_fn=gardner_residual,
) -> tuple[list[dict], list[tuple[sp.Expr, dict]], bool]:
    """Execute N LLM factorization plans and union raw-PDE-verified branches."""
    attempt_records: list[dict] = []
    verified: list[tuple[sp.Expr, dict]] = []
    llm_available = client.available()
    if not llm_available:
        return [
            {
                "attempt_index": 0,
                "status": "unavailable",
                "error": "LLM_API_NOT_CONFIGURED",
                "equations_count": 0,
                "raw_branch_count": 0,
                "verified_branch_count": 0,
            }
        ], verified, False

    payload = {
        "network": _describe_network(record),
        "residual_terms": serialize_residual_terms(residual)["terms"],
        "identity_catalog": rule_catalog()["identity_rules"],
    }
    previous_plans: list[dict] = []

    for index in range(num_attempts):
        response, call_error = sfg._call_with_timeout(
            lambda: client.request_plan(payload, previous_plans),
            llm_timeout,
        )
        if call_error is not None or response is None or not response.get("ok"):
            attempt_records.append({
                "attempt_index": index,
                "status": "invalid",
                "error": call_error or (response or {}).get("error"),
                "equations_count": 0,
                "raw_branch_count": 0,
                "verified_branch_count": 0,
            })
            continue

        plan = response.get("plan")
        previous_plans.append({"attempt": index, "plan": plan, "machine_status": "pending"})
        extraction, extract_error = sfg._call_with_timeout(
            lambda: extract_factorization_equations(
                residual, plan, unknowns, X, T
            ),
            extract_timeout,
        )
        if extract_error is not None or extraction is None:
            attempt_records.append({
                "attempt_index": index,
                "status": "invalid",
                "error": extract_error or "factorization executor returned no result",
                "equations_count": 0,
                "raw_branch_count": 0,
                "verified_branch_count": 0,
            })
            previous_plans[-1]["machine_status"] = "invalid"
            continue

        if not extraction.get("ok"):
            attempt_records.append({
                "attempt_index": index,
                "status": "invalid",
                "error": extraction.get("error"),
                "equations_count": 0,
                "raw_branch_count": 0,
                "verified_branch_count": 0,
            })
            previous_plans[-1]["machine_status"] = "invalid"
            continue

        equations = list(extraction.get("equations", []))
        branches, raw_solutions, solve_error = _solve_and_verify(
            equations, unknowns, expression, solve_timeout, residual_fn=residual_fn
        )
        raw_count = len(sfg._sympy_solution_dicts(raw_solutions)) if raw_solutions is not None else 0
        attempt_records.append({
            "attempt_index": index,
            "status": "valid" if solve_error is None else "solve_failed",
            "error": solve_error,
            "plan": plan,
            "atoms": extraction.get("atoms", []),
            "common_factor": extraction.get("common_factor"),
            "equations_count": len(equations),
            "raw_branch_count": raw_count,
            "verified_branch_count": len(branches),
        })
        previous_plans[-1]["machine_status"] = attempt_records[-1]["status"]
        verified.extend(branches)

    return attempt_records, verified, True


def _union_branches(branch_lists: list[list[tuple[sp.Expr, dict]]]) -> list[dict]:
    """Deduplicate exact branches across all sources by exact expression."""
    by_key: dict[str, dict] = {}
    for branches in branch_lists:
        for expression, record in branches:
            key = sp.srepr(fast_expand(expression))
            if key not in by_key:
                by_key[key] = record
    return list(by_key.values())


def _process_candidate(
    record,
    compiler: AnsatzCompiler,
    client: LLMFactorClient,
    extract_timeout: float,
    solve_timeout: float,
    residual_timeout: float,
    llm_timeout: float,
    num_attempts: int,
    residual_fn=gardner_residual,
    extra_unknowns=(),
) -> dict:
    expression = compiler.compile_ir(record.network_ir).expression
    expression_unknowns = [symbol for symbol in expression.free_symbols if symbol not in (X, T)]
    unknowns = sorted(expression_unknowns + list(extra_unknowns), key=lambda symbol: str(symbol))
    result = {
        "candidate_id": record.candidate_id,
        "structure_signature": record.structure_signature,
        "network_ir": record.network_ir.to_dict(),
        "expression": sp.sstr(expression),
        "unknown_parameters": [str(symbol) for symbol in unknowns],
        "baseline": {},
        "llm_attempts": [],
        "llm_available": False,
        "invalid_plan_count": 0,
        "exact_solutions": [],
        "status": "VERIFICATION_FAILED",
        "failure_reason": None,
    }

    residual, residual_error = sfg._call_with_timeout(
        lambda: residual_fn(expression),
        residual_timeout,
    )
    if residual_error is not None:
        result["status"] = "RESIDUAL_FAILED"
        result["failure_reason"] = f"PDE residual {residual_error}"
        return result

    equations, basis, extract_error = _extract_baseline(residual, extract_timeout)
    baseline_branches: list[tuple[sp.Expr, dict]] = []
    if extract_error is not None:
        result["baseline"] = {
            "status": "extraction_failed",
            "error": extract_error,
            "equations_count": 0,
            "verified_branch_count": 0,
        }
    else:
        baseline_branches, baseline_solutions, baseline_solve_error = _solve_and_verify(
            equations, unknowns, expression, solve_timeout, residual_fn=residual_fn
        )
        result["baseline"] = {
            "status": (
                "success"
                if baseline_solve_error is None
                else ("timeout" if baseline_solve_error == "timeout" else "solve_failed")
            ),
            "error": baseline_solve_error,
            "equations_count": len(equations),
            "basis": [str(symbol) for symbol in basis],
            "raw_branch_count": len(sfg._sympy_solution_dicts(baseline_solutions))
            if baseline_solutions is not None else 0,
            "verified_branch_count": len(baseline_branches),
        }

    llm_attempts, llm_branches, llm_available = _run_llm_attempts(
        expression,
        residual,
        unknowns,
        record,
        client,
        num_attempts,
        extract_timeout,
        solve_timeout,
        llm_timeout,
        residual_fn=residual_fn,
    )
    result["llm_attempts"] = llm_attempts
    result["llm_available"] = llm_available
    result["invalid_plan_count"] = sum(
        1 for attempt in llm_attempts if attempt.get("status") == "invalid"
    )

    all_branches = _union_branches([baseline_branches, llm_branches])
    result["exact_solutions"] = all_branches
    if all_branches:
        result["status"] = "EXACT_VERIFIED"
    else:
        result["failure_reason"] = (
            "no source produced a raw-PDE-certified exact branch"
        )
    return result


def _parallel_worker(task_args):
    """Rebuild per-process objects and reuse the sequential candidate path."""
    (record, pde_name, llm_config_path, extract_timeout, solve_timeout,
     residual_timeout, llm_timeout, num_attempts) = task_args

    from nnsca.compiler.ansatz_compiler import AnsatzCompiler
    from nnsca.search.llm_factor_client import LLMFactorClient

    pde_config = PDE_CONFIG[pde_name]
    prepared = pde_config["runtime"].prepare()
    compiler = AnsatzCompiler()
    client = LLMFactorClient(config_path=llm_config_path)

    return _process_candidate(
        record,
        compiler,
        client,
        extract_timeout,
        solve_timeout,
        residual_timeout,
        llm_timeout,
        num_attempts,
        residual_fn=prepared.residual_fn,
        extra_unknowns=prepared.unknown_symbols,
    )


def _branch_has_complex(branch: dict) -> bool:
    return "I" in str(branch.get("expression") or "") or "I" in str(
        branch.get("constraints") or {}
    )


def _filter_complex(results: list[dict]) -> tuple[list[dict], int]:
    discarded = 0
    for result in results:
        kept = [branch for branch in result["exact_solutions"] if not _branch_has_complex(branch)]
        discarded += len(result["exact_solutions"]) - len(kept)
        result["exact_solutions"] = kept
        if not kept and result["status"] == "EXACT_VERIFIED":
            result["status"] = "VERIFICATION_FAILED"
            result["failure_reason"] = "all verified branches were discarded as complex"
    return results, discarded


def _write_artifacts(
    out_dir: Path,
    config: dict,
    results: list[dict],
    not_run: list[dict],
    elapsed: float,
    complex_discarded: int,
) -> dict:
    all_results = list(results) + not_run
    exact = []
    for result in results:
        for branch in result["exact_solutions"]:
            exact.append({
                "candidate_id": result["candidate_id"],
                "structure_signature": result["structure_signature"],
                "expression": branch["expression"],
                "constraints": branch["constraints"],
                "residual": branch.get("residual", "0"),
            })

    (out_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "candidate_results.json").write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "exact_solutions.json").write_text(
        json.dumps(exact, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    txt_lines: list[str] = []
    for branch in exact:
        txt_lines.extend([
            f"candidate_id={branch['candidate_id']}",
            f"structure_signature={branch['structure_signature']}",
            f"expression={branch['expression']}",
            f"constraints={branch['constraints']}",
            "",
        ])
    (out_dir / "exact_solutions.txt").write_text(
        "\n".join(txt_lines), encoding="utf-8"
    )

    exact_candidates = sum(1 for result in results if result["exact_solutions"])
    exact_branches = len(exact)
    invalid_plans = sum(result["invalid_plan_count"] for result in results)
    statistics = {
        "generated_candidates": len(all_results),
        "processed_candidates": len(results),
        "not_run": len(not_run),
        "exact_candidates": exact_candidates,
        "exact_branches": exact_branches,
        "complex_discarded": complex_discarded,
        "llm_available": config.get("llm", {}).get("api_key_configured", False),
        "invalid_llm_plans": invalid_plans,
        "baseline_verified_branches": sum(
            result["baseline"].get("verified_branch_count", 0) for result in results
        ),
        "llm_verified_branches": sum(
            sum(
                attempt.get("verified_branch_count", 0)
                for attempt in result["llm_attempts"]
            )
            for result in results
        ),
    }
    (out_dir / "statistics.json").write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        config.get("report_title", "LLM Factorization Report"),
        "",
        f"- elapsed seconds: {round(elapsed, 3)}",
        f"- generated candidates: {len(all_results)}",
        f"- processed candidates: {len(results)}",
        f"- not run: {len(not_run)}",
        f"- exact candidates: {exact_candidates}",
        f"- exact branches: {exact_branches}",
        f"- complex discarded: {complex_discarded}",
        f"- invalid LLM plans: {invalid_plans}",
        "",
        "## Candidate plan summary",
        "",
        "| candidate | attempts | invalid | baseline branches | final branches | status |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        baseline_branches = result["baseline"].get("verified_branch_count", 0)
        lines.append(
            f"| {result['candidate_id']} | {len(result['llm_attempts'])} "
            f"| {result['invalid_plan_count']} | {baseline_branches} "
            f"| {len(result['exact_solutions'])} | {result['status']} |"
        )
    lines.extend(["", "## Exact branches", ""])
    if exact:
        for branch in exact:
            lines.append(f"- {branch['candidate_id']}")
            lines.append(f"  - expression: {branch['expression']}")
            lines.append(f"  - constraints: {branch['constraints']}")
    else:
        lines.append("_none_")
    lines.extend(["", "## Failure records", ""])
    failures = [
        result for result in results
        if result["status"] in {"RESIDUAL_FAILED", "VERIFICATION_FAILED"}
    ]
    if failures:
        for result in failures:
            lines.append(
                f"- {result['candidate_id']}: {result['status']}: "
                f"{result.get('failure_reason')}"
            )
    else:
        lines.append("_none_")
    (out_dir / "run_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return statistics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM factorization run")
    parser.add_argument("--pde", choices=["gardner", "ch", "kdv", "mch", "dp", "kairatx"], default="gardner")
    parser.add_argument("--num-attempts", type=int, default=3)
    parser.add_argument("--extract-timeout", type=float, default=120.0)
    parser.add_argument("--solve-timeout", type=float, default=300.0)
    parser.add_argument("--residual-timeout", type=float, default=120.0)
    parser.add_argument("--llm-timeout", type=float, default=120.0)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--candidate-source", choices=["common", "uniform"], default="common")
    parser.add_argument("--llm-config", type=str, default=None)
    parser.add_argument(
        "--widths",
        nargs="+",
        default=[",".join(map(str, widths)) for widths in DEFAULT_WIDTHS],
        help="network widths to run, e.g. 2,3,1 2,2,2,1 2,3,2,1",
    )
    parser.add_argument(
        "--activations",
        type=str,
        default=None,
        help="comma-separated activation names; defaults to COMMON_ACTIVATION_POOL",
    )
    args = parser.parse_args(argv)

    # 在主进程预加载 SimpliPy 引擎，复用 Hugging Face 缓存。
    preload_simplipy_engine()

    pde_config = PDE_CONFIG[args.pde]
    widths = tuple(_parse_width(value) for value in args.widths)
    if args.activations:
        activation_pool = tuple(
            name.strip() for name in args.activations.split(",") if name.strip()
        )
    else:
        activation_pool = COMMON_ACTIVATION_POOL
    if args.candidate_source == "common":
        candidate_irs = generate_common_candidates(CommonPoolConfig())
        generation_method = "common_grammar_pool"
        category = "common_pool"
    else:
        candidate_irs = batch_candidates(widths, activation_pool)
        generation_method = "nnsca_cascade"
        category = "nnsca_cascade"
    prepared = pde_config["runtime"].prepare()
    residual_fn = prepared.residual_fn
    extra_unknowns = prepared.unknown_symbols
    compiler = AnsatzCompiler()
    manager = CandidateManager(compiler=compiler)
    for candidate in candidate_irs:
        manager.register(
            candidate,
            generation_method=generation_method,
            source_type="generated",
            category=category,
            random_seed=0,
        )
    unique = manager.unique_records()
    selected = unique if args.max_candidates is None else unique[: args.max_candidates]
    for record in selected:
        manager.compile_record(record)
    runnable = [record for record in selected if record.compile_status == "SUCCESS"]
    selected_ids = {record.candidate_id for record in selected}

    client = LLMFactorClient(config_path=args.llm_config)
    started = time.time()
    total = len(runnable)
    results_by_id = {}
    print(f"开始计算 {total} 个候选网络，使用 {args.workers} 个并行进程...", flush=True)
    if total:
        task_params = [
            (record, args.pde, args.llm_config, args.extract_timeout,
             args.solve_timeout, args.residual_timeout, args.llm_timeout,
             args.num_attempts)
            for record in runnable
        ]
        completed = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            future_to_record = {
                executor.submit(_parallel_worker, params): params[0]
                for params in task_params
            }
            for future in concurrent.futures.as_completed(future_to_record):
                record = future_to_record[future]
                completed += 1
                try:
                    result = future.result()
                    results_by_id[record.candidate_id] = result
                    status_icon = "✅" if result["status"] == "EXACT_VERIFIED" else "⚠️"
                    print(
                        f"[{completed}/{total}] ({completed / total * 100:.1f}%) 完成 {record.candidate_id} | 状态: {status_icon} {result['status']} | 分支数: {len(result['exact_solutions'])}",
                        flush=True,
                    )
                except Exception as exc:
                    print(
                        f"[{completed}/{total}] ({completed / total * 100:.1f}%) ❌ 候选 {record.candidate_id} 计算异常: {exc}",
                        flush=True,
                    )
                    results_by_id[record.candidate_id] = {
                        "candidate_id": record.candidate_id,
                        "structure_signature": record.structure_signature,
                        "network_ir": record.network_ir.to_dict(),
                        "expression": "EXCEPTION_IN_PARALLEL",
                        "unknown_parameters": [],
                        "baseline": {},
                        "llm_attempts": [],
                        "llm_available": False,
                        "invalid_plan_count": 0,
                        "exact_solutions": [],
                        "status": "RESIDUAL_FAILED",
                        "failure_reason": str(exc),
                    }
        results = [results_by_id[record.candidate_id] for record in runnable]
    else:
        results = []
    results, complex_discarded = _filter_complex(results)
    elapsed = time.time() - started

    processed_ids = {result["candidate_id"] for result in results}
    not_run = []
    for record in manager.unique_records():
        if record.candidate_id in processed_ids:
            continue
        if record.compile_status == "FAILED":
            status = "COMPILE_FAILED"
            failure_reason = record.compile_error or "candidate failed to compile"
        elif record.candidate_id in selected_ids:
            status = "COMPILE_FAILED"
            failure_reason = record.compile_error or "candidate did not compile successfully"
        else:
            status = "NOT_RUN"
            failure_reason = "not processed because the run was bounded"
        not_run.append({
            "candidate_id": record.candidate_id,
            "status": status,
            "failure_reason": failure_reason,
            "structure_signature": record.structure_signature,
            "network_ir": record.network_ir.to_dict(),
            "expression": record.expression,
            "unknown_parameters": [
                str(symbol) for symbol in record.network_ir.parameter_symbols()
            ],
            "exact_solutions": [],
        })

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = pde_config["results_root"] / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "argv": list(sys.argv[1:]) if argv is None else list(argv),
        "timestamp": stamp,
        "python_version": sys.version.split()[0],
        "sympy_version": sp.__version__,
        "pde": pde_config["equation"],
        "pde_name": args.pde,
        "workers": args.workers,
        "report_title": pde_config["report_title"],
        "candidate_source": args.candidate_source,
        "candidate_pool_size": len(candidate_irs),
        "widths": [list(widths_tuple) for widths_tuple in widths] if args.candidate_source == "uniform" else None,
        "activations": list(activation_pool) if args.candidate_source == "uniform" else None,
        "extra_unknowns": [str(symbol) for symbol in extra_unknowns],
        "pde_parameters": prepared.to_dict(),
        "num_attempts": args.num_attempts,
        "timeouts": {
            "extract": args.extract_timeout,
            "solve": args.solve_timeout,
            "residual": args.residual_timeout,
            "llm": args.llm_timeout,
        },
        "llm": client.redacted_config(),
    }
    statistics = _write_artifacts(
        out_dir,
        run_config,
        results,
        not_run,
        elapsed,
        complex_discarded,
    )
    print(json.dumps(statistics, indent=2, ensure_ascii=False))
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
