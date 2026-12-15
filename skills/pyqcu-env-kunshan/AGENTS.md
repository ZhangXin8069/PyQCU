# AGENTS.md — pyqcu-env-kunshan
昆山超算（`kshdnormal` / Hygon DCU Z100SM / DTK 25.04.4）上 PyQCU 与 PyQUDA/QUDA 的环境复现技能。
- 规范全文：`SKILL.md`（frontmatter description 为触发依据）。
- **硬边界 1**：PyQUDA 用 `$PYQUDA_VENV/bin/python`（py3.9，无 torch）；PyQCU 用 `/public/home/jiangxy_1/.venv/bin/python`（py3.8，DTK torch）。两者不得混用；`pyquda_use_torch`/`pyquda_activate` 切换。
- **硬边界 2**：登录节点无 DCU；编译在登录节点 `-j8`，设备运算 `sbatch kshdnormal`。
- **硬边界 3**：`install.sh dcu` 会踩 `pyproject.toml` license；原生库走 `cpp/cuda/qcu/make-dcu.sh build`，桥走手工 cython + g++。
- **硬边界 4**：`libqcu.so` 复制到 `pyqcu/cuda/`（rpath `$ORIGIN`）；PyQCU 运行期 `PYTHONPATH=$REPO`、`LD_LIBRARY_PATH=$REPO/cpp/cuda/qcu:$REPO/pyqcu/cuda`。
- **硬边界 5**：batch 内多 rank 必须用 `refer/huzc/srun_mpi_wrapper.sh`（`srun --mpi=pmix --ntasks=N --cpu-bind=cores`）；直接 `mpirun` 会继承单 CPU cpuset（`affinity_cpus` 全 `[0]`，PyQCU 假慢 10–100×）。全 `[0]` 的结果作废。
- **硬边界 6（严重测试bug I31 更正）**：真正的 PyQCU c128 Clover BiCGStab 混合精度只有 standalone `applyCloverBistabCgQcu` G40 `PYQCU_CLOVER_BISTABCG_MIXED=1`（c64 Krylov + c128 reliable updates/polish），**当前 CUDA 仅单 rank**（`_mixed_should_run()` 要求 `world_size==1`），多 rank 回退 full c128；Kunshan 仅 L24 r1 实测，其余格点/多 rank 是 **实测缺口,待补齐**（不重测不编造）。**`applyCloverMultigridQcu run_mixed()` / `mg_best_c128` / 历史误名 `bicg_c128_mixed_mg`（现名 `mg_mixed_hierarchy`）是 Legacy-MG 混合层级求解器（BiCGStab 外层），不是 Clover BiCGStab 求解器；绝不可当作混合精度 BiCGStab 数据或与 `bicg_c128` 比较**。AC9R 上多 rank G40 混合 BiCGStab 实测为 KUPL 端 2-rank smoke（job 75320465，8³×16，full 0.514 s/60 it/9.788e-11 vs mixed 0.405 s/60 it/9.151e-11；logs/v202612090617.txt），CUDA 端 AC9R 日志仅 1 rank。QUDA 对应开关 `--sloppy-precision single`（QUDA 是 BiCGStab 求解器 mixed，不是 MG）。
- **资源纪律**：同时作业 ≤4、单作业 ≤8 tasks/≤4 cpus/≤2h（L48 生产例外 ≤16 tasks/≤4 节点）；结束 `scancel` 并核 `squeue`。
- 实测基线、作业模板、已知陷阱见 `SKILL.md`；详细历史/最新实测数字与故障记录见 `references/kunshan-benchmark-baseline.md`；全量逐档数据工作簿见 `docs/kunshan_pyquda_pyqucu_measurements.xlsx`（真实 Excel，29 sheets，含批注；28 表仅真正 G40 Clover BiCGStab 同实例对照 + 实测缺口,待补齐；严重测试bug I31 更正 MG 混入；同源 Markdown `-xlsx.md`；`refer/huzc/make_measurements_workbook.py` + `workbook_xlsx.py` 从 JSON 生成）；环境原始配置在 `/public/home/sunpeng_1/configure/lib/kunshan-v20261214/`。 解向量级验收用 `refer/huzc/compare_solutions.py`（当前入口同 spin 基，勿加历史 `--spin-transform V`；见 SKILL.md 顶部更正）。
- 满血 QUDA（DCU）构建树/脚本/CMake 选项/3 个源码补丁/double-MG 边界与重建步骤：`references/quda-dcu-full-build.md`（`scidac` 只读共享树；已安装库为 DTK 25.04.4 + gfx906，当前 CMakeCache 的 DTK 26.04 是重配，勿误用）。
