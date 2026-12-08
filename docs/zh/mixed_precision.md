# 混合精度

PyQCU 的“混合精度”有两种含义，测量报告必须写明用的是哪一种。

## 1. 两段式精化

先做一次完整 complex64 求解，把解升精度作为初值，再做 complex128 修正：

1. 在 complex64 中解 `D x0 = b`，stage 容差只需接近 c64 地板；
2. 令 complex128 的 `x = x0`；
3. 解 c128 修正到生产容差。

c64 阶段只是预条件；最终 c128 解及其独立重算残差才是权威结果。

```bash
python pyqcu/testing/simple/kupl_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --stage-atol 1e-5 --atol 1e-8
python pyqcu/testing/simple/torch_two_stage.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226
```

stage 容差的最优区间是 `1e-3`–`1e-4`；追求更深的 c64 地板是浪费。c64 地板
在 L32 约为 `2e-5`，小格点约为 `2.5e-6`。

## 2. 逐层混合层级

一次 c128 外层求解，粗层用 c64 层级：外层算子与所有残差保持 c128，粗层
求解在 c64 中运行。对应 QUDA 的 `cuda_prec`/`sloppy` 组合。

**KUPL** 支持两层 c128 细/c64 粗 Legacy 层级。c64 粗层是独立
`LatticeSet<float>`，经 `set_ptrs` 扩展槽引用；float 粗层 Krylov 是
BiCGStab。

```bash
python pyqcu/testing/simple/kupl_mixed_mg.py --lat 8 8 8 16 \
  --dof 12 24 --mg-grid 2 2 2 2 --atol 1e-6
```

生产 worker 路径也暴露同一层级：

```bash
python -m pyqcu.testing.simple.mpi.worker --backend kupl \
  --gauge gauge.h5 --source source.h5 --mixed-coarse \
  --lat 8 8 8 16 --grid 1 1 1 1 --mass 0.05 --csw 1.160920226 \
  --dtype c128 --levels 2 --dof 12 24 --mg-grid 2 2 2 2 \
  --restart 5 --atol 1e-6 --output out.h5 --report report.json
```

当前 `--mixed-coarse` 路径只支持单 rank 与文件 gauge。分布式的共享基变体
（c128 粗层资产降精度为 c64）已在代码中，但尚未在多 rank 上实测。

**Torch** 通过 `pyqcu.torch.solver.LegacyCyclePreconditioner`（自适应 c64
cycle）与 `MixedPrecisionVCycle`（固定 V-cycle）支持单次求解混合精度：

```bash
python pyqcu/testing/simple/torch_mixed_vcycle.py --lat 8 8 8 16 \
  --precond cycle --repeat 3
```

固定 V-cycle 数值正确，但在 Torch Legacy 层级上不减少迭代；自适应 cycle
减少外层迭代，是实测有效的配置。

## 验收与诚实的性能口径

* 最终残差始终是用最终精度算子重算的 `||D x - b|| / ||b||`。
* c64 结果不能与 c128 迭代数直接比较：c64 地板会按设计提前停止 stage。
* 混合精度结论必须写明外层精度、粗细层精度、层级深度与墙钟采样策略。
* 单样本墙钟差不是加速。生产结论需要独占节点上的重复测量，并单独记录粗层
  Krylov 迭代。

`8×8×16` 上 KUPL 混合层级是功能 PASS（两种配置真残差都低于 `1e-6`）；多次
运行墙钟比在 `0.79×`–`1.30×` 之间，因此在该体积上**不构成可复现加速**。
两段式配方有更清晰的生产证据。
