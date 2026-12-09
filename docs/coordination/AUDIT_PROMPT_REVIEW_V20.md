# Prompt Review: LLM Factorization Extraction

Status: `LLM_FACTORING_PROMPT_AUDITED`

## 复核对象

`/Users/kang/SIGS/experiments/llm_ch_symbolic/prompts/coefficient_grouping_prompt.txt`
及配套 `grouping_validator.py`、`coefficient_extractor.py`、`symbolic_rule_registry.py`。

## 既有资产可复用

- term-ID 序列化 + “分组必须逐项重构回原残差”的机器复核，是可靠的防伪造机制。
- `llm_client.py` 密钥只走 env/config、结果不落密钥。
- 规则注册表 `rule_id -> executor` 的模式正确，LLM 只能引用机器已知规则。

## 既有 prompt 的局限（必须修改）

1. 生成元写死为 `{x,t,q1,q2,q3}`，`q_i=exp(...)`，无法覆盖 sech/tanh/Jacobi 及
   复合 `sech(sech(...))` 的原子。
2. 明确禁止 LLM 使用函数恒等式（“不得把不同生成元之间的函数关系自行假定为恒等式”），
   与 Maple“先化简再提公因子”的流程相反。
3. 无原子发现与排序机制，无 common_factor 提取，无多尝试协议。

## 新设计（见 V20 任务书与新 prompt）

- LLM 只输出：`rewrites`（注册表规则 id 序列）、`atoms`（按依赖排序的独立原子定义）、
  `common_factor`（可选）。
- 机器独立执行：按序应用规则 → 原子替换为符号 → 校验残差是“原子符号多项式、系数无函数、
  无 x,t” → `Poly.coeffs` → 求解 → 回代验证。
- 多尝试：确定性基线 + N 个 LLM 方案逐个执行，`invalid` 跳过，verified 分支并集去重。
- 精度取舍：运行时逐残差调用 LLM 做方案选择（准确性优先），恒等式目录离线固化；
  LLM 不可用时自动降级为确定性基线。

## 结论

旧 prompt 的结构安全机制保留，但生成元、恒等式、多尝试三处需按新 prompt 放开。
新 prompt 已写入 `/Users/kang/sfg_nnsca/prompts/factorization_prompt.txt`。
