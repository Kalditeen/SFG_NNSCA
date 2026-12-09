# 任务书 V20：LLM 残差因子分解提取器

## 工作目录

`/Users/kang/sfg_nnsca`。参考只读：`/Users/kang/SIGS/experiments/llm_ch_symbolic/`。

## 目标

把求解器的系数提取从“固定基 + Poly.coeffs”改为忠实 Maple 的“代入 → 展开 →
提公因子/化简 → 化成 Σ C_j M_j → C_j=0 → 求解”，其中“选恒等式、选独立原子、
提公因子”由 LLM 决定，所有代数步骤与最终回代验证由 SymPy 确定性完成。

## 一、复用的既有资产（只读参考）

- `experiments/llm_ch_symbolic/src/llm_client.py`：DeepSeek 兼容客户端、env/config 密钥加载、结果不落密钥。
- `experiments/llm_ch_symbolic/src/term_serializer.py`：残差展开成带 id 的加法项。
- `experiments/llm_ch_symbolic/src/grouping_validator.py`：验证 LLM 分组能逐项重构回原残差。
- `experiments/llm_ch_symbolic/src/symbolic_rule_registry.py`：带稳定 rule_id 的恒等式注册表与机器执行器。

## 二、新增实现（sfg_nnsca 内）

1. 扩展恒等式注册表，覆盖当前激活池并全部机器可执行、预验证：
   - `sech^2 + tanh^2 = 1`（含反向）
   - `cosh^2 - sinh^2 = 1`、`sin^2 + cos^2 = 1`
   - `tan = sin/cos`、`sech = 1/cosh`
   - `exp(a+b) = exp(a)exp(b)`（谨慎，仅相位为仿射时）
   - Jacobi：`sn^2+cn^2=1`、`dn^2+m*sn^2=1`、Jacobi 幂化简（复用 sigs/jacobi.py 思路）
   每个规则有稳定 `rule_id`、pattern/replacement、适用条件、`executor(expr)->expr`。
2. 新增 LLM 分解计划接口：
   - 输入：network 结构、展开后的残差项（带 id）、identity_catalog。
   - 输出：`rewrites`（规则 id 序列）、`atoms`（按依赖排序的独立原子定义）、`common_factor`（可选）。
   - prompt 使用 `/Users/kang/sfg_nnsca/prompts/factorization_prompt.txt`。
3. 新增机器校验 + 执行管线（对每个 LLM 方案独立执行）：
   1. 按 `rewrites` 顺序用注册表 executor 处理残差。
   2. 若 `common_factor` 非空，用 `factor_terms`/`div` 验证它整除当前残差。
   3. 按顺序把每个 atom expression 替换为全新符号；替换后残差必须是“原子符号多项式”，
      不含任何 `sp.Function`，且 x,t 只允许出现在原子定义里、不允许残留在系数中。
   4. 校验失败 → 标记该方案 `invalid`，跳到下一个方案，不得污染结果。
   5. 通过后用 `Poly.coeffs` 提取 C_j=0，进入现有 `_solve_equations` → 回代验证。
4. 多尝试驱动（逐个尝试）：
   - 每个候选先跑“确定性基线”（现有提取器），再依次尝试 N 个 LLM 方案。
   - N 默认 3，可配置；每个方案让 LLM 给出与前几次不同的恒等式选择或原子划分。
   - 方案按顺序执行，`invalid` 的跳过；所有通过回代验证的分支取并集去重。
   - 任一方案产出 verified 分支后仍跑完剩余方案，以收集更多分支。
5. 运行入口：
   - `scripts/run_gardner_nnsca_factor.py`（Gardner），并保留 CH/KdV 参数化残差入口可复用。
   - LLM 不可用时自动降级为“仅确定性基线”，不报错、不阻塞。

## 三、验收

1. `[2,3,1]` Jacobi 单节点：LLM 方案产出的 exact 分支与确定性基线一致或更多，且每个分支回代残差恒零。
2. 一个 `[2,2,2,1]` 复合候选：给出至少 3 个 LLM 方案，其中无效方案被正确标记 `invalid` 且不影响有效方案。
3. 每个 verified 分支 `_residual_is_zero` 为真；不得因 LLM 方案错误产生伪解。
4. 复解过滤、txt/json 输出、NOT_RUN 记账、V5-V19 聚焦与核心回归不回归。
5. 报告列明：每候选的 LLM 尝试数、invalid 数、各尝试的 exact 分支数、最终并集分支。

## 四、明确不做

- 不做单神经元复合原子（如 `exp(JacobiCN)`）作为激活。
- 不改 `/Users/kang/SIGS`。
- 不做“层内混合”结构。
- 不覆盖历史结果目录。

## 共享材料

- `/Users/kang/sfg_nnsca/prompts/factorization_prompt.txt`
- `/Users/kang/sfg_nnsca/scripts/pdes/sfg_bbm_21.py`（`_extract_coefficient_equations`、`_solve_equations`、`_residual_is_zero`）
- `/Users/kang/sfg_nnsca/src/sfg/nnsca_cascade.py`
