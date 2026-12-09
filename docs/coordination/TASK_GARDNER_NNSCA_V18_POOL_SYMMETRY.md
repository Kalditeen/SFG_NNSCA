# 任务书 V18：乘积池与复合池对齐

## 工作目录

`/Users/kang/sfg_nnsca`。后续所有修改在此项目进行，不再动 `/Users/kang/SIGS`。

## 问题

`src/sfg/nnsca_cascade.py` 两个激活池不对称：

- `ELEMENTARY_POOL`（跨层复合）：`sech, tanh, cosh, sinh, cos, sin, exp`，缺 `tan`。
- `PRODUCT_POOL`（乘积交互）：`tanh, tan, sech, sin, cos, JacobiCN/SN/DN`，缺 `cosh, sinh, exp`。

## 必做

1. 让两个池的初等函数集合一致为 `{sech, tanh, cosh, sinh, cos, sin, exp, tan}`：

- `ELEMENTARY_POOL` 增加 `tan`。
- `PRODUCT_POOL` 增加 `cosh, sinh, exp`。
- Jacobi 部分保持不变。

2. 调整候选生成，覆盖新增组合：

- 复合候选覆盖 `JACOBI×ELEMENTARY` 双向 + `JACOBI×JACOBI` 全部（从 51/宽
  变为 57/宽），更新 `composition_count_per_width` 默认值。
- 乘积候选数量随池扩大同步更新。

3. 用 `scripts/run_gardner_nnsca_cascade_v14.py` 重跑 Gardner，产出新结果目录，
   报告按宽度统计 EXACT / NO_SOLUTION / TIMEOUT / 失败。

4. 不做单神经元复合激活原子；不改层内混合逻辑。

5. 保持复解过滤、txt/json 输出、NOT_RUN 记录不变；更新相关 focused tests，
   回归测试继续通过。

## 验收

1. 两个池初等函数集合一致。
2. 新增组合进入求解器并在报告中体现。
3. focused + core 回归通过。

## 共享材料

- `/Users/kang/sfg_nnsca/src/sfg/nnsca_cascade.py`
- `/Users/kang/sfg_nnsca/README.md`
