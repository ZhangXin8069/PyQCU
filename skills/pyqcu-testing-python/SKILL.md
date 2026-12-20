---
name: pyqcu-testing-python
description: 当任务涉及 pyqcu/testing/python、纯 Python 算子/求解器测试或 conftest 变体时使用。
---
# pyqcu/testing/python

Main test suite: pure-Python operator and solver tests. These run on CPU, CUDA GPU, or Ascend NPU (via `pyqcu.cann`).

## Test Files

| File | What it tests |
|------|---------------|
| `conftest.py` | Entry point — imports from `pyqcu.testing`, uncomment desired tests |
| `conftest.bistabcg.py` | BiStabCG solver (various lattice sizes, dtype, parity modes) |
| `conftest.clover.bistabcg.py` | Clover BiStabCG solver |
| `conftest.multigrid.py` | Wilson multigrid solver (various lattice sizes, max_level, num_restart) |
| `conftest.clover.multigrid.py` | Clover multigrid solver |

## Usage

Edit the conftest file to uncomment the desired test(s), then run:

```bash
mpirun -np 4 python pyqcu/testing/python/conftest.py
```

## 2026-12-20 新增生产门面测试

- `test_stout_smear_facade.py`：lazy root/别名、硬校验、torch 生命周期与可变列表、
  KUPL 对比 torch（含 `dir_ignore=3`）、CUDA 可用时对比。
- `test_matvec_facade.py`：三端 full Wilson-Clover matvec、批路径、列表替换、KUPL/CUDA 对比。
- `test_laplace_facades.py`：三端 `laplace_matvec`、lane/batch/MPI 接口校验、
  `laplace_eigen` 多 batch/deflation/unit zero mode、KUPL 对比。
- `test_production_mrhs.py`：生产辅助函数（LIME/HDF5 gauge、fermion 全局/local、
  Laplace eigen、SSEN/tSSEE/TSSEE、huzc 12SC）与 `mrhs` 四段式生命周期。

## 2026-12-20 扩展根辅助函数与 4-rank 综合门

- `test_production_helpers_extended.py`：覆盖 67 个新根辅助函数（根导出/几何、布局
  往返含 torch/numpy、LIME/NPY/HDF5、local/global gather、eigen 列表、空间规范场、
  源、旋量基 V、动量模式/相位、γ、边界相位、SHA/norm/relative error、SSEN/TSSEE/12SC
  读取）；与 `test_production_mrhs.py`/三 facade 测试联合 30 passed, 2 skipped。
- `new_facades_mpi.py`（4 rank，`srun --mpi=pmix`）新增 7 项 helper 多 rank 检查
  （geometry/local_gauge_slice/layout_conversion/parity_compact/spatial_gauge/
  eigen_gather/gather_io）；作业 76190161 全部 PASS（含 CUDA stout/matvec/laplace/
  laplace_eigen，CUDA matvec 对 serial torch ~2e-16）。
