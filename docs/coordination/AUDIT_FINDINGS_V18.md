# Audit Findings: Gardner V18 Pool Symmetry

Status: `GARDNER_V18_AUDIT_DONE`

审计线程只读复核。结果目录：
`results/gardner_nnsca_cascade/20261127_010421/`。

## 独立复核

- 全迁移测试套件：`16 passed in 10.98s`（独立复跑）。
- `cascade_candidates_v14()` 总候选 189，按宽度 `[2,3,1]=3`、
  `[2,2,2,1]=57`、`[2,3,2,1]=57`、`[2,2,1]=72`，与报告一致。
- 池子对称成立：`ELEMENTARY_POOL` 与 `PRODUCT_POOL` 的初等部分集合相等，
  均为 `{sech,tanh,cosh,sinh,cos,sin,exp,tan}`。
- 新增组合确实进入求解：复合含 `tan` 的候选 12 个，乘积含 `cosh/sinh/exp`
  的候选 30 个。
- 抽样新增乘积候选 `candidate_0123 (tanh,cosh)`：2 个分支全部
  `CONSTANT_TRIVIAL`，无非退化解、无伪分支。
- 全量 189 候选：`SOLVER_TIMEOUT=0`，伪分支（identity not_verified）=0。

## 结论

V18 的池子对称整改正确且完整，候选从 147 扩到 189 并全部进入求解器。
求解器表现稳定：无超时、无伪分支，每个候选都有确定状态。

科学结论不变：183 个 `VERIFICATION_FAILED` 实际含义是“无非退化精确解”，
18 个 verified 分支仍全部退化为单节点 Jacobi（12 个单节点退化 + 6 个
乘积 DN(m=0) 退化）。**扩展后的池子仍没有发现非退化双层实数精确解。**

## 备注

- `tests/test_solver_v16.py` 将缺失的 `scripts/ch/ch_common.py` 内联为本地
  Maple V4 样例，是迁移适配，未改求解器；该处理合理。
- 下一步瓶颈在构造空间，不在求解器。
