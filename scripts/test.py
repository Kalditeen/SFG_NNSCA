import sys
import time
from pathlib import Path
import sympy as sp

# 确保能找到项目模块
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

# 从主程序导入核心组件
from run_gardner_nnsca_test import (
    _process_candidate,
    preload_simplipy_engine,
    X, T
)
from nnsca.compiler.ansatz_compiler import AnsatzCompiler
from nnsca.search.llm_factor_client import LLMFactorClient
from sfg.network_ir import NetworkIR, Edge
import sfg_bbm_21 as sfg


# ==========================================
# 1. 定义四个方程的残差函数
# ==========================================
def get_residual_fn(pde_name):
    u = sp.Function('u')(X, T)
    u_t = sp.diff(u, T)
    u_x = sp.diff(u, X)
    u_xx = sp.diff(u, X, 2)
    u_xxx = sp.diff(u, X, 3)
    u_xxt = sp.diff(u, X, 2, T)

    if pde_name == "gardner":
        # Gardner: u_t + u*u_x + u^2*u_x + u_xxx = 0
        return lambda expr: sp.diff(expr, T) + expr * sp.diff(expr, X) + expr ** 2 * sp.diff(expr, X) + sp.diff(expr, X,
                                                                                                                3)
    elif pde_name == "mch":
        # mCH: u_t - u_xxt + 3*u^2*u_x = 2*u_x*u_xx + u*u_xxx
        return lambda expr: sp.diff(expr, T) - sp.diff(expr, X, 2, T) + 3 * expr ** 2 * sp.diff(expr, X) - 2 * sp.diff(
            expr, X) * sp.diff(expr, X, 2) - expr * sp.diff(expr, X, 3)
    elif pde_name == "dp":
        # DP: u_t - u_xxt + 4*u*u_x = 3*u_x*u_xx + u*u_xxx
        return lambda expr: sp.diff(expr, T) - sp.diff(expr, X, 2, T) + 4 * expr * sp.diff(expr, X) - 3 * sp.diff(expr,
                                                                                                                  X) * sp.diff(
            expr, X, 2) - expr * sp.diff(expr, X, 3)
    elif pde_name == "mkdv":
        # mKdV: u_t + 6*u^2*u_x + u_xxx = 0
        return lambda expr: sp.diff(expr, T) + 6 * expr ** 2 * sp.diff(expr, X) + sp.diff(expr, X, 3)
    else:
        raise ValueError(f"Unknown PDE: {pde_name}")


# ==========================================
# 2. 设定测试结构和方程列表
# ==========================================
TEST_COMBOS = [
    ("sin", "cos"),
    ("tan", "tanh"),
    ("sin", "cosh"),
    ("sin", "sinh"),
]
# 在这里选择你要测试的方程
PDE_LIST = ["dp"]


def build_test_motif(phase_count, source_activations, terminal):
    ir = NetworkIR(ir_id=f"test_{'-'.join(source_activations)}_{terminal}")
    for index in range(1, phase_count + 1):
        ir.add_phase(f"p{index}")
    phase_ids = [f"p{index}" for index in range(1, phase_count + 1)]
    source_ids = []
    for index, activation in enumerate(source_activations):
        node_id = f"g{index}"
        ir.add_compute(node_id, activation, [phase_ids[index]], bias=0)
        edge_key = (phase_ids[index], node_id)
        ir.edges[edge_key] = Edge(
            edge_id=ir.edges[edge_key].edge_id,
            source=edge_key[0], target=edge_key[1], weight=1,
        )
        source_ids.append(node_id)
    terminal_id = "terminal"
    if terminal == "product":
        ir.add_product(terminal_id, source_ids)
    else:
        ir.add_compute(terminal_id, terminal, source_ids, bias=0 if terminal == "exp" else None)
    ir.set_linear_output(list(source_ids) + [terminal_id])
    ir.metadata.update({
        "source_type": "test_grammar_pool", "generation_rule": "test_motif",
        "phase_count": phase_count, "source_activations": list(source_activations), "terminal": terminal,
    })
    ir.validate()
    return ir


class DummyRecord:
    def __init__(self, candidate_id, network_ir):
        self.candidate_id = candidate_id
        self.network_ir = network_ir
        self.structure_signature = network_ir.signature()
        self.compile_status = "SUCCESS"
        self.compile_error = None


def run_test():
    print("🚀 正在预加载 Simplipy 引擎...")
    preload_simplipy_engine()
    print("✅ 引擎加载完毕\n")

    compiler = AnsatzCompiler()
    client = LLMFactorClient(config_path=None)

    for pde_name in PDE_LIST:
        print(f"\n{'=' * 70}")
        print(f"🔥 正在测试方程: 【 {pde_name.upper()} 】")
        print(f"{'=' * 70}")

        residual_fn = get_residual_fn(pde_name)
        extra_unknowns = ()  # 这些方程没有额外的全局常数 k

        test_id = 0
        for combo in TEST_COMBOS:
            for terminal in ["product", "exp"]:
                test_id += 1
                print(f"\n🔍 [{test_id}] 结构: {combo} -> {terminal.upper()}")

                ir = build_test_motif(3, combo, terminal)
                record = DummyRecord(f"test_{combo[0]}_{combo[1]}_{terminal}", ir)

                start_time = time.time()
                try:
                    result = _process_candidate(
                        record, compiler, client,
                        extract_timeout=900.0,  # DP 复杂结构放宽到 900s
                        solve_timeout=900.0,  # DP 复杂结构放宽到 900s
                        residual_timeout=900.0,
                        llm_timeout=10.0,
                        num_attempts=0,
                        residual_fn=residual_fn,  # 传入当前方程的残差函数
                        extra_unknowns=extra_unknowns,
                    )
                except Exception as e:
                    print(f"   ❌ [系统崩溃]: {e}")
                    continue

                elapsed = time.time() - start_time
                baseline = result.get("baseline", {})

                print(f"   [耗时]: {elapsed:.1f} 秒")
                print(f"   [基线提取]: {baseline.get('equations_count', 0)} 个方程")

                status = baseline.get("status")
                if status == "extraction_failed":
                    print(f"   ❌ [提取失败]: {baseline.get('error')}")
                elif status in ("timeout", "solve_failed"):
                    print(f"   ❌ [求解失败]: {baseline.get('error')}")
                elif baseline.get('raw_branch_count', 0) == 0:
                    print("   ⚠️ [求解结果]: 无解 (纯代数方程无实根)")
                else:
                    print(f"   ✅ [代数求解]: 找到 {baseline.get('raw_branch_count')} 个根")
                    print(f"   🎯 [残差验证]: {baseline.get('verified_branch_count')} 个精确解！")
                    if result["exact_solutions"]:
                        for sol in result["exact_solutions"]:
                            print(f"      🌟 真解: {sol['expression']}")

    print("\n" + "=" * 70)
    print("🏁 测试结束。")


if __name__ == "__main__":
    run_test()
