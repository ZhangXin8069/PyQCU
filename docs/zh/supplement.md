# 补充

## 规范布局与约定

- 规范场：`[3, 3, 4, x, y, z, t]`（规范 `CCDxyzt`）；费米子：
  `[4, 3, x, y, z, t]`（`SCxyzt`）；时空维永远是最后四轴。
- 根辅助函数在名称中编码布局（`CCDXYZT`、`SCXYZT`、`CCDxyzt`、`SCxyzt`、
  `Cxyz`、`ECxyz` 等）：全局数组用大写 `XYZT`，按 rank 切分的本地数组用小写
  `xyzt`；大小写对应全局/本地尺寸，不可混用。
- HDF5/LIME 数据集以 `t` 为最快轴（LIME payload 为 `z,y,x` 序）；布局转换
  统一使用根 `get_*`/`save_*` 辅助函数，不要手写 reshape。
- 边界相位为四方向 ±1（`boundary_phase`）或时间方向符号（`t_boundary`）；
  `get_boundary_phase_word_from_boundary_phase` 生成 4-bit ABI 字用于诊断。
  奇偶压缩布局将时间轴压成 `T/2`；不要把完整场手工 reshape 成奇偶布局。
- 一个 Python 进程对应一个 MPI rank 与一张设备；`grid_size` 定义四维进程
  网格，每个 rank 只持有/生成自己的本地块（尺寸为 `whole_lat_size /
  grid_size`）。

## 原生后端与 ABI 对等性

| 属性 | `cuda-qcu` | `kupl-qcu` |
|---|---|---|
| 目标硬件 | NVIDIA GPU / 海光 DCU | x86_64 / aarch64 CPU |
| 实现 | C++ CUDA/DCU kernel + Cython 桥 | 独立 C++17 MPI + OpenMP 库 |
| C ABI 符号数 | 52 | 52（全对等；CUDA-only 0） |
| Legacy MG | 2–4 层、in-run setup、tagged transition builder | 2 层（in-run 与分布式 setup） |
| 融合多右端 | Legacy-MG 与 standalone Clover BiCGStab | Legacy-MG 与 standalone Clover BiCGStab |
| 多 rank 融合 MG | 支持 | 支持（L8/L16 探针与 CUDA 跨端对照 PASS） |
| 混合粗层 / fine64 | 支持 | 支持（同一融合路径，L8 对比 CUDA 解差 4.2e-7） |

内部 C ABI 入口（`apply*Qcu`、`get*Qcu`、`verify*Qcu`）属于实现细节；用户程序
使用前几页的根门面与根辅助函数。

## 生产验证门

- **独立残差**：始终用不同算符路径重算 `||A x - b|| / ||b||`（例如根
  `pyqcu.matvec` 或生产脚本中的 CPU 对照），不得只依赖求解器递推残差。
- **MG 门**：有效 MG 运行在逐源报告里必须满足 `preconditioner_gate_events == 0`
  且 `preconditioner_gate_disabled == False`。
- **配置身份**：比较性能前记录格点、本地尺寸、MPI 网格、dtype、mass/kappa、
  csw、边界相位、solver/levels、`dof`、`mg_grid`、`mu_pre`/`mu_post`、容差、
  源类型与坐标、规范场身份/SHA-256、硬件（GPU/DCU/CPU、内存、NUMA）、
  编译器/工具链版本与库 SHA-256。缺失身份信息的墙钟不可比。
- **快速门**：`python -m pyqcu.test --quick` 在 `8x8x8x16` c64 单 rank 上运行
  30 个 tier-0 用例（无数据文件），是快速正确性端口，不是性能基准。
- **多 rank 门**：通过 MPI 运行 `python -m pyqcu.test --quick` 或随包发行的
  多 rank 测试驱动；`SKIP` 不得当作 `PASS`。

## 发布与开发说明

- 0.5.3 完成 T1-T8 生产实测收尾阶段：补齐 CUDA/KUPL/Torch MRHS 批量与尾批
  语义、Legacy-MG `levels=2..4` 与 setup 优化，为 L48 矩阵加入
  `--skip-postprocess`/`--source-count` 暂时妥协路径，并发布 54 单元最终实测
  工作簿 `docs/PyQCU_final_measurements_20261223.xlsx`（L48 行标记 temporary
  compromise）；T6 levels 趋势保留为待解决问题。
- 0.5.2 修复 pip 安装态原生库解析：包内 KUPL/CUDA 库优先于环境中的其他
  `libqcu.so` 与覆盖变量，CUDA 桥以 `DT_RPATH` 加载伴随库，`pyqcu --selftest`
  在实际映射外来 `libqcu.so` 时 fail-closed；同时 `refer/runs/` 示例按
  refer/huzc 12SC 与 refer/sush tSSEE（E=2、128 源）约定更新并归档运行日志。
- 0.5.1 新增三端可用的根门面 `pyqcu.gauss_gauge`，将文档功能实例改为开头
  集中预设参数、规范场必过 `pyqcu.stout_smear` 的完整可复制脚本，并在
  `refer/runs/` 留下 12 组多 rank L8/L24 参考运行脚本。
- 0.4.0 引入融合多右端内核与 C++ levels=3 tagged Galerkin transition builder；
  0.4.1 修复 NVIDIA CUDA 构建：DTK/AMDGPU float 舍入 inline asm 仅在 AMDGPU
  目标保留，其他目标使用 `__fmul_rn`/`__fadd_rn`/`__fsub_rn`/`__fmaf_rn`；
  DTK 库与资产 hash 不变。
- 0.5.0 把 KUPL/CUDA ABI 闭合到 52/0（含 transition builder），完成 KUPL
  融合多右端的多 rank、混合精度粗层与 fine64 对等实现，并把站点重组为根 API
  门面 + `cuda-qcu`/`kupl-qcu` 生产主体。
- 随包发行的 tier-0 快速门与文档示例是发布正确性门；历史测量日志与硬件
  工作簿归档在源码仓库 `logs/` 与 `data/` 下，不在本文档站内。
- 完整根辅助函数列表见“辅助功能”页；新的生产代码应只导入根快捷入口，并把算法/
  配置状态放在显式门面参数中，不要直接访问内部后端模块。
