# 任务书 V19：三节点交互 + CH/KdV 入口

## 工作目录

`/Users/kang/sfg_nnsca`。参考只读：`/Users/kang/SIGS/src/pdes/ch.py`、`bbm.py`。

## 一、三节点交互（加和，不是替代）

单隐藏层 `[2,3,1]`，三个节点 `h1_0,h1_1,h1_2`，生成：

- 3 个两两乘积节点：`m_01, m_02, m_12`
- 1 个三乘积节点：`m_012 = h1_0*h1_1*h1_2`
- 输出 sources 同时包含：`h1_0, h1_1, h1_2, m_01, m_02, m_12, m_012`

输出仍是线性加和，单节点项、两节点项、三节点项全部保留，不互相替代。
激活从现有池取组合，进求解器重跑 Gardner。

## 二、CH / KdV 方程入口

1. 新增 `src/pdes/ch.py` 与 `src/pdes/kdv.py`：

```text
CH:  u_t + 2*kappa*u_x - u_{xxt} + 3*u*u_x - 2*u_x*u_xx - u*u_xxx = 0
KdV: u_t + 6*u*u_x + u_xxx = 0   （系数可调）
```

2. 关键：把 `AutomaticSolver`/`Stage2Adapter` 的残差参数化，当前硬编码
   `from pdes.gardner import gardner_residual`。改成运行时传入
   `residual_fn` 与 `pde_equation`，Gardner 调用保持默认不变。

3. 新增 runner：`scripts/run_ch_nnsca.py`、`scripts/run_kdv_nnsca.py`，
   复用 `CandidateManager -> AnsatzCompiler -> Stage2Adapter ->
   AutomaticSolver` 链路。

4. KdV 已知 `sech^2` 孤立子解：确认激活池/乘积能表达 `sech^2`
   （可用 `sech_pow2` 原子或 `sech*sech` 乘积），构造不出时在报告里写原因。

## 三、网络结构

四种：`[2,3,1]`、`[2,2,2,1]`、`[2,3,2,1]`、`[2,3,2,1,1]`。

- 前三种现有生成器覆盖。
- `[2,3,2,1,1]` 是三层隐藏 `(3,2,1)` + 输出，需新增候选生成。

## 验收

1. 三节点交互加和结构进入求解器并写回 status。
2. CH/KdV 两个入口可运行，四种结构各自出报告与精确解 txt/json。
3. 构造出论文已知解则列明；未构造出则明确记录，不误标。
4. 复解过滤、回代验证、回归测试不破坏。

## 共享材料

- `/Users/kang/sfg_nnsca/src/sfg/nnsca_cascade.py`
- `/Users/kang/sfg_nnsca/src/sfg/network_ir.py`
- `/Users/kang/sfg_nnsca/src/nnsca/search/automatic_solver.py`
- 只读参考：`/Users/kang/SIGS/src/pdes/ch.py`、`bbm.py`
