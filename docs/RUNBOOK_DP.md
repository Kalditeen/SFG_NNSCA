# DP 全量搜索运行手册

这份文档给负责在服务器上执行 DP 方程全量候选搜索的人使用。执行逻辑和
代数求解逻辑已经封装好，运行者不需要修改 Python 代码，只需要准备环境、
启动任务并查看输出。

## 1. 目标

运行 Degasperis-Procesi 方程的全量 common 候选池搜索：

- 主入口：`scripts/run_dp_nnsca_factor.py`
- 候选池：common grammar pool，约 6000 个去重候选
- 并行方式：多进程并行，默认 16 个 worker
- 求解方式：系数提取 -> 代数求解 -> 原始 PDE 残差回代验证

## 2. 推荐硬件

- CPU：AMD Threadripper 1950X，16 核 / 32 线程
- GPU：2080 Ti，当前符号求解路径基本不使用 GPU
- 内存：建议 64 GB 或以上

默认 `--workers 16` 对应 16 个物理核心。如果内存不足或系统不稳定，可以
改成 12。

## 3. 环境准备

```bash
cd /path/to/sfg_nnsca

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-optional.txt
```

`requirements.txt` 是核心依赖，`requirements-optional.txt` 里的 `symox` 和
`simplipy` 能明显加速大规模候选求解，建议安装。

DP 默认 `--num-attempts 0`，不会调用 LLM，因此不需要配置 API Key。如果
之后要开 LLM 因子分解尝试：

```bash
cp config/llm_config.example.json config/llm_config.json
# 编辑 config/llm_config.json，填入真实 api_key
```

`config/llm_config.json` 已被 `.gitignore` 排除，不要提交到 GitHub。

## 4. 启动前验证

先跑一个小的 uniform 候选集，确认环境、并行 worker 和结果写入都正常：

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

预期：

- 输出 `开始计算 4 个候选网络，使用 2 个并行进程...`
- 4 个候选全部完成
- `exp` 候选可能报告 `EXACT_VERIFIED`

再运行相关测试：

```bash
pytest tests/test_v20_factorization.py -q
```

预期 `11 passed`。

## 5. 完整运行

前台运行：

```bash
cd /path/to/sfg_nnsca
python3 scripts/run_dp_nnsca_factor.py
```

后台运行并保留日志：

```bash
cd /path/to/sfg_nnsca
nohup python3 scripts/run_dp_nnsca_factor.py \
  > dp_full_run.log 2>&1 &
```

查看实时进度：

```bash
tail -f dp_full_run.log
```

停止任务：

```bash
pkill -f run_dp_nnsca_factor.py
```

完整运行默认参数：

```text
--pde dp
--num-attempts 0
--candidate-source common
--extract-timeout 1200
--solve-timeout 1800
--residual-timeout 1200
--workers 16
```

这些默认值定义在 `scripts/run_dp_nnsca_factor.py`。手动传参会覆盖默认值。

## 6. 常用参数

| 参数 | 含义 |
|---|---:|
| `--candidate-source common` | 使用 common grammar pool，约 6000 个候选 |
| `--candidate-source uniform` | 只生成指定宽度和激活函数的 uniform cascade，适合调试 |
| `--max-candidates N` | 最多处理前 N 个候选，适合限流测试 |
| `--workers N` | 并行进程数，默认 16 |
| `--extract-timeout N` | 系数提取单次超时，DP 默认 1200 秒 |
| `--solve-timeout N` | 代数求解单次超时，DP 默认 1800 秒 |
| `--residual-timeout N` | 残差计算单次超时，DP 默认 1200 秒 |

不要为了缩短总耗时随意减小超时参数。超时只负责截断异常路径，正常复杂
分支需要足够时间完成。

## 7. 输出位置

每次运行都会在下面生成一个时间戳目录：

```text
results/dp_nnsca_factor/YYYYmmdd_HHMMSS/
```

目录内文件：

```text
run_config.json        # 本次运行的参数和超时设置
candidate_results.json # 每个候选的完整结果
exact_solutions.json   # 已验证精确解的机器可读结果
exact_solutions.txt    # 已验证精确解的人类可读结果
statistics.json        # 汇总统计
run_report.md          # Markdown 报告
```

最重要的指标：

- `processed_candidates`：已处理的候选数
- `exact_candidates`：找到精确解的候选数
- `exact_branches`：精确解分支总数
- `not_run`：因 `--max-candidates` 截断而未处理的候选数

## 8. 并行实现说明

`scripts/run_gardner_nnsca_factor.py` 中的 `_parallel_worker` 在子进程内
重建 compiler、PDE runtime 和 LLM client，然后复用原来的
`_process_candidate`。候选的编译、系数提取、求解和残差验证逻辑没有改变，
只是把串行循环改成了 `ProcessPoolExecutor` 并行执行。
