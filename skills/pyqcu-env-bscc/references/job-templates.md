# 资源纪律与 sbatch 作业模板

本文件覆盖三件事：**登录节点禁令**、**可复制的作业模板**、**5/10 分钟看门狗**
（健康检查 + 超时终止并留证）。所有阈值都在实测中验证过。

## 1. 登录节点资源纪律（硬性）

BSCC 登录节点是共享资源。实测负载（2026-12-01 16:35）：

```text
up 20 days, 122 users, load average: 101.14, 103.69, 100.52   # 仅 48 核
```

122 个用户、48 核跑到 load 101，意味着**任何额外长时进程都会直接伤害他人**。

### 禁止

| 禁止项 | 原因 |
|---|---|
| 全量 `pytest pyqcu/testing` / `pytest pyqcu/testing/python` | 分钟级到小时级，且常驻内存数 GB |
| 后台 `nohup ... &` 跑训练/求解/矩阵扫描 | 脱离终端后不会被会话回收，无人看管 |
| `python -m pyqcu.test --quick` 之外的一切测试套件 | `--quick` 已是 19 个 tier 0 用例的快速门 |
| 任何 `multiprocessing` / `torch` 多线程默认并行度的长任务 | `OMP_NUM_THREADS` 未限制时会吃满 48 核 |
| `pip install` 编译型包（PyQUDA、CUDA 扩展） | 编译期 `nvcc -j` 会占满 CPU；**本技能记录的 PyQUDA 安装是例外，见下** |

### 允许

- 只读检查：`import`、`--help`、`--list`、`git`、`ls`、`grep`、静态分析。
- 单文件短门，且显式限线程 + 硬超时：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 120 python -m pyqcu.test --quick
```

- 编译型安装（如本技能的 PyQUDA）：必须是**独占、限线程、可中断**的一次性操作，
  且安装完立即结束，不常驻：

```bash
export OMP_NUM_THREADS=4
timeout 1500 python -m pip install --no-build-isolation --no-deps "PyQUDA==0.10.54"
```

本技能实测该构建在 4 线程下约数分钟完成；若节点 load > 80，改到计算节点跑
（模板见 §3，把 payload 换成安装命令即可）。

### 后台进程必须显式清理

```bash
pkill -f "pyqcu.test" ; pkill -f "quda_bistabcg" ; pkill -f "quda_multigrid"
ps -eo pid,etime,cmd | grep -E "pyqcu|quda_" | grep -v grep   # 必须为空
```

本项目已经发生过一次真实事故：把 `pyqcu.test --quick` 挂在登录节点后台跑 10 分钟以上，
被用户明确叫停；对应纪律已写入 `skills/pyqcu-testing` 与根 `AGENTS.md` 反模式。

## 2. 作业模板（格式与 `~/sleep.sh` 一致）

`~/sleep.sh` 是本机公认的最小模板：`--gpus=1`、`--time=5`、不写 `--cpus-per-task`、
source `bscc-v20261015/env.sh`。本技能的所有模板沿用这一形态。

```bash
#!/bin/bash
#SBATCH -J PyQCU-<TAG>
#SBATCH --output=/home/bingxing2/home/scx8080/PyQCU/data/<dir>/%j.out
#SBATCH --error=/home/bingxing2/home/scx8080/PyQCU/data/<dir>/%j.err
#SBATCH --gpus=1
#SBATCH --time=5

unset PYTHONPATH                                  # 关键：见 pyquda-install.md §6
source /home/bingxing2/home/scx8080/configure/lib/bscc-v20261015/env.sh
cd /home/bingxing2/home/scx8080/PyQCU || exit 1
```

要点：

- **`--time=5` 是分钟**（不是小时）。`gpu` 分区 `MaxTime=UNLIMITED`，但模板默认 5 分钟。
- **不写 `--cpus-per-task`** 时，`JobDefaults=DefCpuPerGPU=32` 会按 32 CPU/GPU 分配，
  `TRES=cpu=32,mem=...,gres/gpu=1`。这比写 `--cpus-per-task=8` 更快拿到分配
  （实测：8 CPU 版本排队 2 小时未起，32 CPU 默认版本 30 秒内起）。
- **`--output`/`--error` 写到 `data/`**：`data/**` 只跟踪三个文件，作业产物不会污染 Git。
- **`unset PYTHONPATH` 必须在 source 之前**，否则提交时的旧路径会被带进作业。

## 3. 5/10 分钟看门狗（默认策略）

规则：**运行 5 分钟做健康性检查，超过 10 分钟直接终止并留证调试**。

- 5 分钟：判断任务是"在正常推进"还是"卡死/空转"；
- 10 分钟：硬性终止，保存现场（进程树、GPU 状态、日志尾、Python 栈），转 debug。

### 3.1 直接可用的完整模板

保存为 `scripts/bscc_job_template.sh`（本技能自带），改两处即可用：`-J` 名称与
payload 命令。

```bash
#!/bin/bash
#SBATCH -J PyQCU-<TAG>
#SBATCH --output=<ABS>/%j.out
#SBATCH --error=<ABS>/%j.err
#SBATCH --gpus=1
#SBATCH --time=15

set -u
unset PYTHONPATH
source /home/bingxing2/home/scx8080/configure/lib/bscc-v20261015/env.sh
cd /home/bingxing2/home/scx8080/PyQCU || exit 1

HEALTH_SECONDS=${WATCHDOG_HEALTH_SECONDS:-300}    # 5 min
KILL_SECONDS=${WATCHDOG_KILL_SECONDS:-600}        # 10 min
LOG=${SLURM_JOB_ID}.payload.log

run_payload() {                                    # ← 只改这里
    python -u pyqcu/testing/simple/quda_bistabcg.py \
        --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 \
        --tol 1e-6 --max-iter 500 --warmup 0 --repeats 1 \
        --report r.json
}

run_payload >"$LOG" 2>&1 &
PID=$!

health() {                                         # 5 min: 只诊断，不杀
    echo "=== HEALTH @ ${1}s (pid=$PID) ==="
    if kill -0 "$PID" 2>/dev/null; then
        echo "status=RUNNING"
        ps -o pid,etime,pcpu,pmem,rss,stat,cmd -p "$PID"
        nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw \
                   --format=csv,noheader
        echo "log lines: $(wc -l <"$LOG")"
        tail -5 "$LOG"
    else
        echo "status=EXITED"
    fi
}

dump_and_kill() {                                  # 10 min: 留证后强杀
    echo "=== HARD STOP @ ${1}s (pid=$PID) ==="
    ps -eo pid,ppid,etime,pcpu,rss,stat,cmd --forest | head -40
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
    echo "--- last 60 log lines ---"; tail -60 "$LOG"
    if command -v py-spy >/dev/null 2>&1; then
        py-spy dump --pid "$PID" || true
    else
        echo "(py-spy 不可用；无栈转储)"
    fi
    kill -TERM "$PID" 2>/dev/null; sleep 10
    kill -KILL "$PID" 2>/dev/null
    echo "status=KILLED_BY_WATCHDOG"
}

START=$(date +%s)
HEALTH_DONE=0
while kill -0 "$PID" 2>/dev/null; do
    NOW=$(( $(date +%s) - START ))
    if [ "$HEALTH_DONE" -eq 0 ] && [ "$NOW" -ge "$HEALTH_SECONDS" ]; then
        health "$NOW"; HEALTH_DONE=1
    fi
    if [ "$NOW" -ge "$KILL_SECONDS" ]; then
        dump_and_kill "$NOW"; wait "$PID" 2>/dev/null
        echo "WATCHDOG_EXIT=124"; exit 124
    fi
    sleep 10
done

wait "$PID"; RC=$?
echo "payload exit=$RC elapsed=$(( $(date +%s) - START ))s"
cat "$LOG"
exit "$RC"
```

与之等价的精简版（不写看门狗、只靠 Slurm 超时）适合**已确认能在 1 分钟内跑完**的冒烟：

```bash
timeout 200 python -u pyqcu/testing/simple/quda_bistabcg.py ... ; echo "exit=$?"
```

### 3.2 阈值怎么定

| 任务类型 | 健康检查 | 硬终止 | `--time` | 依据 |
|---|---|---|---|---|
| 单卡冒烟（`8^3x16`、identity gauge） | 60 s | 180 s | 5 | 实测 25 s 完成，留 7× 余量 |
| 单卡真实组态（L24 `24^3x64`） | 5 min | 10 min | 15 | 默认策略 |
| 多 rank / 多卡求解 | 5 min | 10 min | 15 | 同上，改 `--gpus`/`--ntasks` |
| MG cache 构建 | 15 min | 45 min | 60 | 历史 L24 cache 构建需 493 s，10 min 会误杀 |
| 全矩阵扫描（多作业） | 每作业 5 min | 每作业 10 min | 15 | 靠作业数扩展，不靠单作业变长 |

**放宽原则**：只在有实测依据时放宽（如上表 MG cache 的 493 s）；放宽必须在作业脚本
注释里写明实测来源与倍数余量，不得凭感觉。**收紧**不需要依据——默认就是 5/10。

**轮询粒度**：看门狗每 `sleep 10` 检查一次，所以实际触发点会比阈值晚 0–10 s。用 5/10
分钟的阈值时这点误差可以忽略；做单元自测（例如设 `WATCHDOG_KILL_SECONDS=5`）时两个
阈值可能在同一轮询点触发，看起来"健康检查与强杀同时发生"，这是预期行为。

### 3.3 判定"卡死"还是"慢"

5 分钟健康检查时看三样：

1. `log lines` 是否比启动时增长——QUDA/PyQCU 求解器每迭代都会打印残差；
2. `utilization.gpu` 是否非零——0% 且日志不涨 = 卡在 MPI/halo/驱动；
3. `stat` 列：`S`（睡眠）可能是正常 I/O 等待，`D`（不可中断睡眠）通常是
   文件系统/驱动 hang，`R` 高 `pcpu` 才是真在算。

三者都正常才继续跑；否则提前 `dump_and_kill`，不必等到 10 分钟。

## 4. 实测记录（阈值来源）

| 作业 | 提交 → 启动 | 运行时长 | 结果 |
|---|---|---|---|
| `1736830` | 15:52 → 16:53（PENDING Priority） | — | 8 CPU 请求，排队 2 小时，已取消 |
| `1736845` | 16:34 → 未起 | — | 32 CPU 请求，仍排 Priority，已取消 |
| `1736850` | 16:52 → QOS 拒绝 | — | `gpu_mig` 需 `qinghua_mig` QOS，本账号无权 |
| `1736854` | 16:12 → 16:12:56 | 21 s | 段错误（`PYTHONPATH` 污染 0.3.2），`exit=139` |
| `1736871` | 16:14 → 16:14:52 | 25 s | 精度位冲突，`exit=1` |
| `1736944` | 16:25 → 16:25:27 | 25 s | **PASS**，30 it，`1.36e-07` |

结论：本机 `gpu` 分区排队主要受 `Priority` 影响，与请求的 CPU 数关系不大；作业本身
25 s 完成，所以 5/10 分钟阈值对冒烟任务极其宽松，主要防的是"卡在 MPI/halo 上无限等"。

## 5. 失败后的标准动作

1. 读 `%j.out` 与 `%j.err`，先看 `exit=` 与最后一屏 stderr；
2. 对照本技能的 `pyquda-install.md` §5/§6 判断是精度位还是 `PYTHONPATH`；
3. 用 `scontrol show job <id>` 区分"被 Slurm 杀（TIMEOUT/OOM）"与"自己段错误"；
4. 修正后**换一个 down 目录或删掉旧 report** 再跑，避免读取上次的 `PASS` JSON 误判
   （驱动写 report 是覆盖式，但 `r-*.json` 残留会让人以为这次成功了）；
5. 记录到 `logs/vYYYYMMDD.txt`；若阈值需要调整，同步本文件 §3.2 的表。
