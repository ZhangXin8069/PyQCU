# QUDA 单功能测试约定

每个脚本只验证一个 QUDA 接口或求解器功能；测试必须提供可复现输入，并在可用时用 PyQCU 纯 PyTorch 算子复算相对残差。缺少 `pyquda`、CuPy 或 CUDA 设备时，测试应明确跳过。

当前维护入口为 `test_gauss_gauge.py`、`test_wilson_dslash.py`、`test_clover_dslash.py`、
`test_wilson_bistabcg.py`、`test_wilson_multigrid.py`、`test_clover_bistabcg.py` 和
`test_clover_multigrid.py`。公共 `common.py` 固定 QDP `[d,t,z,y,x,3,3]`、`[q,t,z,y,x/2,s,c]`
与 PyQCU `[... ,x,y,z,t]` 的往返转换；每个入口先运行纯 PyTorch 参考，只有显式具备 pyquda/CUDA
时才扩展到 QUDA 调用，缺依赖必须输出可解释的 skip。

QUDA 与 QCU 不得在同一进程混用；实际 QUDA 调用仅在显式设置
`RUN_QUDA_TESTS=1 QUDA_UNSAFE_INPROCESS=1` 时启用。**正式跨后端对照应走
`python -m pyqcu.test --backend compare`（含 `quda/solve/bistabcg` 与
`quda/dslash/wilson` 两个参考用例）；`pyqcu/testing/qcu/strict/quda_comparison/`
的双进程运行器保留为历史/专项基准。**

独立入口统一默认使用 `8 8 8 16` 正确性格点，并在开头打印脚本说明和输入参数，
运行中显示阶段进度与耗时，结束时汇总总耗时。可通过 `--lat X Y Z T`、`--mass M`、
`--no-doc` 和 `--no-progress` 调整运行方式；pytest 调用会自动忽略 pytest 自身的
命令行参数。`16 16 16 16` 只能作为性能、容量或历史数据点。

## 2026-12-20

`compare_new_facades.py` 用 prepare/qcu/quda/compare 分角色在相同 canonical 输入上
对照 `pyqcu.stout_smear`/`matvec`/`laplace_matvec`/`laplace_eigen`/`mrhs` 与 QUDA；
`srun --mpi=pmix --ntasks=1` 启动 PyQUDA 角色，`--spin-basis` 传
`data/tmp/quda-pyqcu/t_dir_V_correct.json`，`QUDA_KAPPA_NORMALIZATION` 与 PyQCU 直接
同标度（stout 三端 rel ~1e-14、matvec ~6e-16、laplace ~1e-16、laplace_eigen λ 2.2e-13）。
`compare_quda_reference.py` 为历史骨架，其 CAPABILITY 表过时。

`production_cuda_l24.py` 是真实 L24x64 LIME 4-rank CUDA 门面生产测量脚本
（grid 2x2x1x1，local 12x12x24x64，stout→matvec→laplace_matvec(与 torch 同配置对拍)
→laplace_eigen；严格 timeout，root 写 production.json）。2026-12-20 实测数据见
`logs/v20261220.txt` 与 `data/tmp/l24-cuda-prod-*/production.json`。
