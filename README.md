# sfg_nnsca

SFG + NNSCA 自动化精确解搜索项目。当前主线任务是搜索
**Degasperis-Procesi (DP)** 方程的精确解。

流程为：构造 NNSCA 网络候选 -> 编译为试探解 -> 代入 PDE 残差 ->
提取公共因子和系数方程 -> 代数求解 -> 使用原始残差回代验证。

## 当前入口

DP 方程的主入口是：

```text
scripts/run_dp_nnsca_factor.py
```

它会自动使用：

- `--pde dp`
- `--candidate-source common`
- `--workers 16`
- `--num-attempts 0`
- `--extract-timeout 1200`
- `--solve-timeout 1800`
- `--residual-timeout 1200`

完整的服务器运行说明见 [docs/RUNBOOK_DP.md](docs/RUNBOOK_DP.md)。

## 快速开始

```bash
cd sfg_nnsca

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-optional.txt
```

小规模验证：

```bash
python3 scripts/run_dp_nnsca_factor.py \
  --candidate-source uniform \
  --widths 2,3,1 \
  --activations tanh,sin,cos,exp \
  --max-candidates 4 \
  --workers 2 \
  --extract-timeout 15 \
  --solve-timeout 30 \
  --residual-timeout 15
```

完整 DP 搜索：

```bash
python3 scripts/run_dp_nnsca_factor.py
```

后台运行：

```bash
nohup python3 scripts/run_dp_nnsca_factor.py > dp_full_run.log 2>&1 &
```

## 目录结构

```text
sfg_nnsca/
├── README.md                        # 项目说明
├── requirements.txt                 # 核心依赖
├── requirements-optional.txt        # 可选加速依赖
├── .gitignore                       # 排除密钥、结果和缓存
├── config/
│   ├── llm_config.example.json      # LLM 配置模板，可安全提交
│   └── llm_config.json              # 本地真实配置，已被 gitignore
├── docs/
│   ├── RUNBOOK_DP.md                # DP 全量运行手册
│   └── coordination/                # 历史开发与审计文档
├── prompts/
│   └── factorization_prompt.txt     # LLM 因子分解提示词
├── results/
│   └── dp_nnsca_factor/             # DP 运行结果，已被 gitignore
├── scripts/
│   ├── run_dp_nnsca_factor.py       # DP 主入口
│   ├── run_gardner_nnsca_factor.py  # 共享 runner，包含并行 worker
│   ├── run_gardner_nnsca_test.py    # 早期串行/测试 runner
│   ├── pdes/
│   │   └── sfg_bbm_21.py            # 系数提取与代数求解器
│   ├── run_ch_nnsca_factor.py
│   ├── run_mch_nnsca_factor.py
│   └── run_kdv_nnsca_factor.py
├── src/
│   ├── sfg/                         # NetworkIR、候选生成、去重与结构分析
│   ├── nnsca/                       # 编译器、搜索器、LLM 因子客户端
│   ├── pdes/                        # Gardner/CH/KdV/mCH/DP 残差定义
│   └── sigs/                        # Jacobi 椭圆函数符号与数值支持
└── tests/
    ├── test_v20_factorization.py    # 因子分解路径测试
    └── ...
```

## DP 运行参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--candidate-source` | `common` | `common` 为全量候选池，`uniform` 为调试用小候选集 |
| `--max-candidates` | `None` | 最多处理前 N 个候选 |
| `--workers` | `16` | 并行进程数，匹配 1950X 的 16 个物理核 |
| `--extract-timeout` | `1200` | 系数提取单次超时，单位秒 |
| `--solve-timeout` | `1800` | 代数求解单次超时，单位秒 |
| `--residual-timeout` | `1200` | 残差计算单次超时，单位秒 |
| `--num-attempts` | `0` | LLM 因子分解尝试次数，DP 默认关闭 |

`run_dp_nnsca_factor.py` 已预设这些 DP 参数，手动传参可以覆盖默认值。

## 输出

每次运行在 `results/dp_nnsca_factor/YYYYmmdd_HHMMSS/` 下生成：

```text
run_config.json
candidate_results.json
exact_solutions.json
exact_solutions.txt
statistics.json
run_report.md
```

`run_report.md` 和 `exact_solutions.txt` 适合人工检查，
`exact_solutions.json` 适合后续程序处理。

## 测试

```bash
pytest tests/test_v20_factorization.py -q
```

当前相关测试为 `11 passed`。

## 注意事项

- `config/llm_config.json` 包含 API Key，不要提交到 GitHub。
- `results/`、`__pycache__/`、`.pytest_cache/`、`.idea/`、`.DS_Store` 都已在
  `.gitignore` 中排除。
- `symox` 和 `simplipy` 是可选加速依赖，缺失时会自动回退到 SymPy。
- DP 默认不调用 LLM，不需要配置 API Key 也能完整运行。

Kairat-X 方程的入口是 `scripts/run_kairatx_nnsca_factor.py`，标准形式为
`q_tt + q_xxxt - 3*(q_x*q_t)_x = 0`，默认参数与 DP 全量运行保持一致。
