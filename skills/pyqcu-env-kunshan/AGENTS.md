# AGENTS.md — pyqcu-env-kunshan
昆山超算（`kshdnormal` / Hygon DCU Z100SM / DTK 25.04.4）上 PyQCU 与 PyQUDA/QUDA 的环境复现技能。
- 规范全文：`SKILL.md`（frontmatter description 为触发依据）。
- **硬边界 1**：PyQUDA 用 `$PYQUDA_VENV/bin/python`（py3.9，无 torch）；PyQCU 用 `/public/home/jiangxy_1/.venv/bin/python`（py3.8，DTK torch）。两者不得混用；`pyquda_use_torch`/`pyquda_activate` 切换。
- **硬边界 2**：登录节点无 DCU；编译在登录节点 `-j8`，设备运算 `sbatch kshdnormal`。
- **硬边界 3**：`install.sh dcu` 会踩 `pyproject.toml` license；原生库走 `cpp/cuda/qcu/make-dcu.sh build`，桥走手工 cython + g++。
- **硬边界 4**：`libqcu.so` 复制到 `pyqcu/cuda/`（rpath `$ORIGIN`）；PyQCU 运行期 `PYTHONPATH=$REPO`、`LD_LIBRARY_PATH=$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda`。
- **硬边界 5**：batch 内多 rank 必须用 `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N --cpu-bind=cores`）；直接 `mpirun` 会继承单 CPU cpuset（`affinity_cpus` 全 `[0]`，PyQCU 假慢 10–100×）。全 `[0]` 的结果作废。
- **硬边界 6**：PyQCU c128 BiCGStab 混合精度分两条路径：① standalone `applyCloverBistabCgQcu` G40 `PYQCU_CLOVER_BISTABCG_MIXED=1`（c64 Krylov + c128 真残差）**当前仅单 rank**，多 rank 回退 full c128；② **多 rank 混合精度 BiCGStab** 走 `applyCloverMultigridQcu` 混合层级 `run_mixed()`（c128 fine + c64 coarse/fine64，`PYQCU_MG_COARSE_C64=1`+`PYQCU_MG_FINE64=1`（L48 可无 fine64），固定 `--outer bicgstab`；日志 `Mixed-precision BiCGStab`），支持 MPI 多 rank；补测配置 `bicg_c128_mixed_mg`（§6.5）。QUDA 对应开关 `--sloppy-precision single`。
- **资源纪律**：同时作业 ≤4、单作业 ≤8 tasks/≤4 cpus/≤2h（L48 生产例外 ≤16 tasks/≤4 节点）；结束 `scancel` 并核 `squeue`。
- 实测基线、作业模板、已知陷阱见 `SKILL.md`；详细历史/最新实测数字与故障记录见 `references/kunshan-benchmark-baseline.md`；全量逐档数据工作簿见 `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（真实 Excel，28 sheets，含批注；同源 Markdown `-xlsx.md`；`refer/huzc/make_measurements_workbook.py` + `workbook_xlsx.py` 从 JSON 生成）；环境原始配置在 `/public/home/sunpeng_1/configure/lib/kunshan-v20261214/`。 解向量级验收用 `refer/huzc/compare_solutions.py`（当前入口同 spin 基，勿加历史 `--spin-transform V`；见 SKILL.md 顶部更正）。
- 满血 QUDA（DCU）构建树/脚本/CMake 选项/3 个源码补丁/double-MG 边界与重建步骤：`references/quda-dcu-full-build.md`（`scidac` 只读共享树；已安装库为 DTK 25.04.4 + gfx906，当前 CMakeCache 的 DTK 26.04 是重配，勿误用）。
