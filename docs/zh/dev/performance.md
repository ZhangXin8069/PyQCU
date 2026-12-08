# 性能测量

PyQCU 不承诺某个基准数字，而是提供让结果可比较的测量协议。一个数字只有
同时给出硬件身份、算子、精度、源与独立重算残差才有意义。

## 需要记录什么

每条性能行必须写明：

* **硬件**：CPU 型号/核数，或 GPU/DCU 型号、compute capability、显存、
  驱动与 CUDA/DTK 版本；CPU 行还要记录 NUMA 绑定与 `OMP_NUM_THREADS`。
* **构建**：PyQCU 版本、原生库路径与 SHA256、编译选项（CUDA 的 `sm_XX`）、
  是否为当前机器构建。
* **物理**：格点、mass/`kappa`、`csw`、边界相位、涂抹、规范场身份
  （文件 SHA256 或 seed）、源类型/坐标。
* **求解器**：后端、求解器、容差、`max_iter`、多重网格层数/dof/MG 网格、
  restart。
* **结果**：迭代数、独立真残差、墙钟采样策略（warmup、重复数、
  median/min/max）。

迭代数与独立残差是机器无关判据，跨机器必须逐项一致。墙钟只有在硬件身份
相同的行之间才能比较；CPU 与 GPU 行不合并成单一加速比。

## 验收

complex64 的可表示地板约为 `max(atol, 2048 * eps32) ≈ 2.4414e-4`。在
complex64 里请求 `1e-10` 会停在地板。complex128 生产求解用
`1e-8`–`1e-10`。

权威残差始终是

```text
||D x - b|| / ||b||
```

用最终精度算子重算，绝不是求解器递推残差。KUPL/CUDA 原生 worker 把它写入
JSON 报告的 `final_true_residual`。

## 参考配置

这些行是完整可复现配置的示例，不是排名；绝对秒数只属于所列硬件。

| 配置 | 硬件 | 格点/精度 | 结果 |
|---|---|---|---|
| KUPL 奇偶-Schur BiCGStab，1 rank × 4 OpenMP 线程 | Intel i7-13620H，1 NUMA | `8×8×16×16`, c64 | 26 次，真残差 2.28e-7，求解 0.127 s |
| CUDA Clover BiCGStab，1 进程/1 设备 | RTX 4060 Laptop，sm_89，CUDA 12.4 | `8×8×16×16`, c64 | 26 次，真残差 2.96e-7，求解 0.039 s |
| CUDA Legacy-MG vs QUDA GCR-MG | A100-PCIE-40GB | `32³×64`, c64 | QCU 1/2/4 rank 0.2145 / 0.2195 / 0.2183 s；QUDA 0.4824 / 0.3144 / 0.2875 s |

第三行是历史 GPU 对照，只能在同 A100 级别上复现；来源见 `docs/` 下的开发者
报告。

## 如何测量

使用源码 checkout 的驱动，不要手写计时器。它们把求解窗口与独立残差分离开，
并输出 JSON。

```bash
# Generate a deterministic gauge field
python pyqcu/testing/simple/give_gauss_gauge.py \
  --lat 8 8 16 16 --seed 42 --sigma 0.1 --backend torch \
  --output gauge.h5

# KUPL whole solve + independent full-lattice residual
python pyqcu/testing/simple/kupl_bistabcg.py \
  --lat 8 8 16 16 --dtype c64 --mass 0.17 --csw 1.0 \
  --atol 1e-6 --max-iter 1000 --seed 42 --gauge gauge.h5 \
  --output solution.h5 --report report_kupl.json

# Torch MRHS shared-setup comparison (shared vs per-source hierarchy)
python pyqcu/testing/simple/torch_mrhs.py --lat 4 4 4 8 --batch 4 --levels 2
```

调度器运行请用生产 worker（见 {doc}`../usage`），它在一个 JSON 中记录
MPI 网格、rank、亲和性与独立残差。

## 内存

`8×8×16×16` complex64（16,384 站点）：

| 对象 | 字节 |
|---|---|
| 规范场 `[3,3,4,X,Y,Z,T]` | 4.72 MB |
| 费米子 `[4,3,X,Y,Z,T]` | 1.57 MB |
| 单奇偶 Clover `[4,3,4,3,X,Y,Z,T/2]` | 9.44 MB |

KUPL 单 rank 驱动保留四个 Clover 张量（约 52 MB），外加独立残差的临时
complex128 拷贝。CUDA 设备工作集同量级；小格点上 context 与分配器占主导。

## 注意

* 历史报告产生于本树不可用的硬件与 checkout，绝对秒数不是规格。
* 为其他架构构建的原生库可以 import，但首次调用失败；记录路径与 SHA256。
* 单样本不是测量；使用 warmup + 多次重复并报告 median 与离散度。
* 跨后端一致性用 `python -m pyqcu.test` 与同输入驱动核对，不要比较不相关的
  基准行。

## 历史测量（仅供开发者参考）

以下行仅作 provenance 保留。所列硬件与 checkout 不在当前工作树中；绝对秒数
不是面向用户的规格，CPU 与 GPU 行从不合并成单一加速比。

| 用例 | 平台 | 格点/精度 | 结果 | 对照 |
|---|---|---|---|---|
| CUDA BiCGStab vs QUDA | Tesla V100-SXM2-32GB, sm_70 | 24³×64, c64 | 0.147801 s / 18 次 | QUDA 0.156680 s / 19 次 → 1.060× |
| KUPL parity-Schur BiCGStab | Intel Xeon E5-2696 v3, 18 核 | 24³×64, c64 | 8 ranks×2 线程：7.532 s / 19 次 | 1 rank×4 线程 19.229 s → 2.553× |
| CUDA Legacy-MG vs QUDA GCR-MG | A100-PCIE-40GB | 32³×64, c64 | 1/2/4 ranks：0.2145 / 0.2195 / 0.2183 s | QUDA 0.4824 / 0.3144 / 0.2875 s → 2.2495× / 1.4323× / 1.3166× |
| CUDA native BiCGStab | A100-PCIE-40GB | 32³×64, c64 | 1 rank 0.1224 s；2 ranks 0.1154 s | QUDA 0.1304 / 0.0961 s → 1.065× / 0.833× |
| CUDA Strict-MG vs QUDA aligned MG（历史；Strict 已事实弃用） | Tesla V100-SXM2-32GB | 8×8×8×16, c64 | 0.021693 s / 10 次 | QUDA 0.144755 s / 8 outer GCR → 6.673× |
| CUDA(HIP) Legacy-MG | DCU Pre-Wukong D160A1, gfx906 | 24³×64, c64 | 1/2/4 ranks：0.3017 / 0.4619 / 1.0247 s | QUDA 阻塞；无加速比 |

发布时的本机测量（`8x8x16x16`、c64）见上面的参考配置表。
