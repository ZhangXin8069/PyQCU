# 真正的多重网格（level >= 2）

只有一层的“MG”调用其实是细空间 Krylov 求解器换了名字，没有粗空间，不能作为
MG 示例。下面的例子全部建立**至少两层的真实层级**（`--levels 2`）：

* Torch 直接通过 `pyqcu.solver.Multigrid` 暴露层级；
* KUPL 建立原生 c128 层级（可选 c64 粗层），并在求解期间保持粗层资产存活；
* CUDA/DCU 把预构建的 33 张量粗层 cache 装入 `set_ptrs`，运行原生 Legacy-MG
  外层求解器。

## Torch：两层 Legacy 层级

```python
# pseudo-code: gauge/clover/dtype/device come from the surrounding program
from pyqcu.solver import Multigrid

mg = Multigrid(
    variant="legacy", backend="torch",
    dtype_list=[dtype, dtype], device_list=[device, device],
    U=gauge, clover_term=clover, kappa=kappa, u_0=u_0,
    max_level=2, min_size=2,
    mg_grid_size=[2, 2, 2, 2], dof_list=[12, 4],
    tol=1e-6, max_iter=300, num_restart=5,
    support_parity=True, boundary_phase=phase,
    verbose=False, process_grid=grid)
mg.setup()
solution = mg.solve(source)
```

完整 CLI 版本就是生产指南程序：

```bash
python production.py --kernel torch-qcu --solver mg --levels 2 \
  --dof 12 4 --lat 4 4 4 8 --mass 0.05 --tol 1e-6
```

实测（4³×8，c64，单 CPU rank）：68 次外层迭代，solve 1.843 s，独立真残差
1.09e-6（c64 验收地板内 PASS）。

## KUPL：原生两层层级

```bash
python pyqcu/testing/simple/kupl_mrhs.py --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160920226 --levels 2 --dof 12 24 \
  --atol 1e-6 --max-iter 300 --dtype c128 --batch 1
```

驱动建立 c128 细层、c64/c128 粗层资产和一个原生层级，然后在该层级上逐右端项
求解。它打印 `setup_seconds`、逐 RHS `seconds` 和独立 `relative_residual`
（不是递推残差）。

实测（8³×16，c128，单 CPU rank）：setup 21.45 s，solve 6.16 s，
残差 9.83e-7（PASS）。

## CUDA/DCU：带粗层 cache 的两层

先构建一次 33 张量粗层 cache，再在求解器中加载：

```bash
python pyqcu/testing/simple/build_full_mg_cache.py \
  --gauge gauge_8x8x8x16_c128.h5 --lat 8 8 8 16 \
  --mass 0.05 --csw 1.160587196 --dtype c128 \
  --dof 12 24 --mg-grid 2 2 2 2 --nv-iters 2 --seed 42 \
  --build-device cpu --output cache-8x8x8x16-c128.h5

python -m pyqcu.testing.simple.mpi.worker \
  --backend cuda --torch-device cuda \
  --gauge gauge_8x8x8x16_c128.h5 --source source_8x8x8x16_c128.h5 \
  --lat 8 8 8 16 --grid 1 1 1 1 --mass 0.05 --csw 1.160587196 \
  --dtype c128 --levels 2 --dof 12 24 --mg-grid 2 2 2 2 \
  --coarse-cache cache-8x8x8x16-c128.h5 --stout-nstep 0 --stout-rho 0 \
  --boundary-phase 1 1 1 1 --atol 1e-6 --max-iter 300 \
  --outer fgmres --smoother mr --mu-pre 0 --mu-post 20
```

实测（8³×16，c128，单 Z100SM）：level 2，原生 Legacy-MG 外层 FGMRES+MR，
solve 0.0916 s，独立真残差 3.16e-8（PASS）。cache identity 会核对 lattice、
dtype、mass、csw、dof、`mg_grid`、seed、stout 与边界相位；来自其它算符的
cache 会被拒绝，而不是静默复用。

## level=1 不是 MG 示例

`--levels 1` 调用的是细空间求解器，作为基线有用，但没有粗算符、没有
restriction/prolongation、也没有粗层求解。用户示例和性能表中不得把它写成
multigrid。
