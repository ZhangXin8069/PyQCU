# 快速开始

本页是从安装到一次可验证生产求解的最短路径。完整程序见 {doc}`usage`；
这里只说明如何开始。

## 1. 安装与验证

```bash
pip install pyqcu
pyqcu --json        # 包位置与后端可用性
pyqcu --selftest    # 每个可用内核跑一次小规模求解
```

KUPL 或 CUDA 显示 `SKIP` 表示该可选原生库没有安装，不是安装失败；
`FAIL` 表示内核实际运行了，但独立残差检查未通过。

## 2. 运行生产程序

复制 [`docs/zh/guide/production.py`](guide/production.py) 并运行。它会读取或
生成规范场，做 stout 涂抹，构造 Laplace 本征矢源，求解，验证真残差，并写出
HDF5 + JSON：

```bash
# Torch 内核（CPU），小格点
python production.py --kernel torch-qcu --dtype c64 --device cpu \
  --lat 8 8 8 16 --mass 0.05 --csw 1.160920226 --tol 1e-6 \
  --solver mg --levels 2 --dof 12 12 \
  --stout-nstep 1 --source laplace-eigen \
  --output solution.h5 --report report.json
```

把 `--kernel` 换成 `kupl-qcu`（CPU）或 `cuda-qcu`（一个进程一张卡）。
省略 `--grid` 时按 MPI world size 自动分配 rank 网格。

## 3. 读取结果

程序打印一行摘要并写出 `report.json`：

```text
kernel=torch-qcu solver=legacy-mg residual=9.8e-07 acceptance=2.4e-04 status=PASS
iters=50 timers=... total=4.5s
```

* `status=PASS`：独立重算的 `||D x - b|| / ||b||` 低于
  `max(10*tol, 2048*eps)`。
* `status=FAIL`：未达标；不发布解文件。
* 退出码 2 且显示 `SKIP`：请求的原生内核不存在。

## 4. 下一步

* {doc}`usage` — 完整注释程序、输入输出格式与全部用户选项。
* {doc}`solvers` — 求解器选择与 MG 控制。
* {doc}`mixed_precision` — c64/c128 精化。
* {doc}`install` — 可选原生构建。
* {doc}`troubleshooting` — 常见错误。
