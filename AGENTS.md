# AGENTS.md — PyQCU

PyQCU：Lattice QCD 的 Python/Cython 库 —— CUDA 与鲲鹏/NUMA CPU 加速的
Wilson/Clover Dirac 算子、BiStabCG 与多重网格求解器、stout smearing、
规范场生成，MPI 分布于 4D 进程网格。

> 2026-09-27 测试迁移：顶层 `examples/` 已整体删除，原内容按 backend 分类迁入
> `pyqcu/testing/`（`pyqcu`、`qcu`、`quda`、`pyquda` 等）。新代码、文档和命令
> 必须使用新路径；历史 `logs/` 中的旧路径仅作为当时记录保留。
>
> 2026-09-27 文件分类：独立文档的规范位置是 `docs/**`，当前任务尚未归档的
> 日志与阶段报告位于 `logs/**`。阶段结果先提交并打 tag 归档，随后在后续清理
> 提交中删除工作区报告副本；标签是历史报告的唯一规范归档，通过
> `git show <tag>:<path>` 读取。HDF5/SO/DAT/CSV/SVG 及构建安装树留在
> `data/**`，测试及其他代码统一进入 `pyqcu/testing/**`。
> 完整规则见 `docs/ORGANIZATION.md`。

## 概要命令

- 环境：`source ./env.sh`（LD_LIBRARY_PATH、PYTHONPATH、MPI root 运行权限）
- 构建 C++ CUDA 后端：`bash ./build-nv.sh`（→ `libqcu.so`，内部调用
  `cpp/cuda/qcu/make-nv.sh`）
- 构建 C++ DCU/DTK 后端：`QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu`
- 构建独立 KUPL CPU 后端：`cd cpp/kupl/qcu && bash make.sh`（变量与原 CMake 入口一致）
- 构建 Cython 扩展：`bash ./install.sh`（setup.py build_ext --inplace）
- 生产求解：`python pyqcu/testing/simple/solve_case.py --backend cuda|quda|kupl`（原子写解，
  失败不发布）；性能测量用 `compare_three_way.py`，说明见 `pyqcu/testing/simple/README.md`
- 测试：正式快速端口 `python -m pyqcu.test --quick`（随包发行，安装态可跑；`--list` 列出
  31 个已声明 tier 0 用例（默认启用 30 个；Strict-MG 弃用用例需 `--include-deprecated`）
  与生效配置，`--lattice-size`/`--lattice-grid`/`--mg-grid`、
  `--gauge`/`--source`、`--mass`/`--kappa`/`--csw`、`--solver`/`--dslash`、`--device`、
  `--backend` 的 `cpu`/`dcu`/`npu` 别名等选项只改参数与筛选；`--mode list/prepare/prewarm/
  solve/merge/run/validate` 是 full-mode 工作台账，`--threads` 只在 torch runner 应用、
  KUPL/CUDA runner 仅记录）；非正式
  集成/性能套件只在 checkout：`cd pyqcu/testing && pytest .`；MPI 单文件：`mpirun -np 4 python pyqcu/testing/python/conftest.py`
- Git 标签：`stab<N>`/`dev<N>`/`bug<N>` 独立编号 + 子版本（如 `stab15_1`），见 tag 技能
- Python ≥ 3.9，依赖 PyTorch、Cython、mpi4py、h5py、numpy、CUDA toolkit；TileLang 可选

## 架构：三个执行层级

1. **Torch 后端**（`pyqcu/torch/dslash/`、`pyqcu/torch/solver/`、`pyqcu/torch/smear/`、`pyqcu/torch/tools/`）— PyTorch/CANN 实现，跑 CPU/CUDA/昇腾 NPU。公共物理/布局定义保留在 `pyqcu/lattice/`，公共 MPI/HDF5/env/budget 工具保留在 `pyqcu/tools/`，三后端 `Multigrid` 选择器保留在 `pyqcu/solver/multigrid/`。顶层 `pyqcu/dslash|solver|smear|tools` 只作兼容门面。所有 Python 代码 `import pyqcu.cann as _torch`，不得直接 `import torch`（NPU 不支持复数张量，cann 层自动分解实虚部）。
2. **C++ CUDA 后端**（`cpp/cuda/qcu/`）— 手写 CUDA 内核 + MPI halo 交换，经 Cython 桥 `pyqcu/cuda/qcu/qcu.pyx` 暴露，生产路径。
3. **C++ KUPL CPU 后端**（`cpp/kupl/qcu/`）— 独立 C++17 MPI+OpenMP 实现，
   不引用 CUDA 源码；经 `pyqcu/kupl/qcu.py` 的 `ctypes` 绑定使用相同
   `params/argv/set_ptrs` 与控制生命周期。

## 关键惯例

- **参数协议**：`params`（int32[58]，dev84 起 `_MG_USE_DEFLATE_=55`/`_MG_MU_PRE_=56`，dev87 起 `_MG_USE_INIT_GUESS_=57`=x0 热启动开关，warm 时以 fermion_out 预填解为初值）、`argv`（float[8]，槽 7 为 `_CSW_`）、`set_ptrs`（int64[101]，槽 100 是四位边界相位掩码）三个扁平张量桥接 Python↔C++；`pyqcu/cuda/define.py` 与 `cpp/cuda/qcu/include/define.h` 必须同步。
- **`_SET_PLAN_` 计划选择**：-2 Laplacian、-1 Gauss gauge、0 Wilson dslash、1 BiStabCG/CG、2 Clover dslash。
- **Multigrid 默认路线**：`Legacy-MultiGrid` 是 QCU 默认 multigrid 求解器，也是日常开发、调试和优化对象；`Strict-MultiGrid` 只在显式 `variant="strict"` 或直接构造 `StrictMultigrid` 时启用，用于对照、算法参考和特殊备选。
  **Strict-MG 事实弃用（2026-12-09）**：保留接口与既有回归，任何构造都发出
  `StrictMultigridDeprecationWarning`；除非用户强制要求动 Strict-MG，后续批次
  强制跳过 Strict-MG 的更新与优化。
- **调用生命周期**：普通单操作事务使用 `applyInitQcu` → 操作 → `applyEndQcu` →
  `params[define._SET_INDEX_] += 1`。`applyEndQcu` 按**当前**索引释放对象，
  不能先递增再 end。普通 scratch 只使用 `set_ptrs[0:30]`；
  `_SET_PTRS_COARSE_BASE_=30` 之后保留给 coarse/strict 指针。新代码优先使用
  `QcuRuntime.call/operation()`；Strict 多调用生命周期在同一私有槽位内保持索引不变。
- **张量布局**：规范场 `[3,3,4,Lx,Ly,Lz,Lt]`、费米子场 `[4,3,Lx,Ly,Lz,Lt]`、Clover 项 `[4,3,4,3,Lx,Ly,Lz,Lt]`；时空维永远是最后 4 轴（`...xyzt`），ward 索引用负整数（`wards['x']=-4`）。HDF5 内部用 `zyxt` 序，经 `ccdxyzt2ccdptzyx`/`scxyzt2psctzyx` 转换。
- **语言规范（硬性，2026-12-20）**：第一方代码（`pyqcu/**`、`cpp/**`、根脚本）的注释与 docstring 统一使用规范英文表述（面向后续 agent 与开发者），新增或修改代码不得写中文注释，触碰到的既有中文注释须改为英文；`docs/**`、`logs/**`、`skills/**` 正文以中文为主（面向开发者）；`README.md`/`README.zh-CN.md` 与 ReadTheDocs `docs/en`/`docs/zh` 中英文并行（面向用户）。历史日志原件可保留原文，审计时按只读存档处理。
- **日志约定**：`PYQCU::MODULE::SUBMODULE:\n message`，由 verbose 标志控制。
- **环境默认值**：`source ./env.sh` 导出当前仓库优先的 `PYTHONPATH`、`PYQCU_ROOT`，
  以及 `PYQCU_CUDA_LIB`、`PYQCU_DCU_LIB`、`PYQCU_KUPL_LIB`；KUPL 默认库路径是
  `cpp/kupl/qcu/libqcu.so` 稳定软链接，指向当前 build 中的实际库。
- **运行时 block-size 与求解器自动调优**：CUDA/DCU 生产内核的启动 block-size 可由
  环境变量 `PYQCU_CUDA_BLOCK_SIZE`（16/32/64/128/256）在 `LatticeSet::init()` 设置
  （缺省编译期 256；Strict/固定宽核不随之改变）。生产调优 CLI 为
  `python -m pyqcu.tools.solver_tune`（需源码 checkout 的 `pyqcu.testing` 驱动；
  固定 rank 数下自动扫求解器预设 × 合法 4D grid × block-size/线程数，带子进程硬超时、
  `min_wall_ms` 剪枝、独立真残差/预条件门控与 JSON+profile/record CSV 记录，见
  `skills/pyqcu-tune/SKILL.md`）。
- **环境复用是强制前置检查（硬性要求）**：任何涉及原生后端、DCU/GPU、QUDA/PyQUDA、
  MPI 实测或外部数据集的任务，**动手前必须先读 `skills/pyqcu-env-*/SKILL.md`**
  （当前：`pyqcu-env-ac9r`＝AC9R/SCNet 的 Hygon DCU Z100SM + DTK 25.04.2 +
  已建成的 QUDA/PyQUDA；`pyqcu-env-kunshan`＝昆山超算 Hygon DCU Z100SM +
  DTK 25.04.4，PyQUDA 0.10.51 + QUDA 1.1.0 共享安装；`pyqcu-env-bscc`＝BSCC A100；
  `pyqcu-env-nsls`＝LX2）。
  这些 skill 记录的是**已经实测通过**的环境（版本、路径、模块切换方式、作业模板、
  已知失败模式），不是待验证的建议。

  硬性判据：
  1. **禁止在未读对应 `pyqcu-env-*` 的情况下宣称"环境阻塞""设备不可用""从未运行"**
     ——先核对该 skill 的「实测基线」与「快速套用」两节，确认是不是已经配好。
  2. **登录节点无 `/dev/kfd` / `rocm-smi` 报 `No DRM devices` 只说明设备不在登录节点**，
     不等于 DCU/GPU 不可用；DCU 计算必须按 skill 的作业模板 `sbatch`。
  3. **编译、`pip`、建 venv、元数据查询在登录节点做**（受 `pyqcu-env-ac9r` 的
     资源纪律约束：限线程、不并行重负载）；只有真正需要设备的 `pyquda.init()` /
     设备内存运算才提交作业。
  4. 环境结论必须写明依据：`source ~/env.sh` 后的版本号、`ldd` 结果、实际作业日志。
     没有这些证据时只能写「未验证」，不得写「不可用」。
- **计算资源上限是硬性要求（违反即任务失败）**：本集群的机时是共享稀缺资源，
  不是"能跑就跑"。任何派发子代理或自行提交作业之前，必须遵守（**2026-12-07
  17:00 用户指示适当放开；调度器硬限制仍以 `scontrol`/`sbatch --test-only`
  实测为准**）：
  1. **同时存在的作业数 ≤ 4**。提交新作业前先 `squeue -u $USER` 查队列；
     空闲才能提交。**不得并行铺开多个节点做同类测量。**
  2. **单个作业 `--ntasks ≤ 8`、`--cpus-per-task ≤ 4`、`--time ≤ 02:00:00`**。
     分区每节点 32 CPU / 4 DCU，超过节点容量会被调度器拒绝；需要更多资源时
     按节点容量拆分或降规模，不得绕过调度器限制。**L48 生产 MG 例外
     （2026-12-07 20:06 用户指示）**：L48（48³×96、c128）的 cache 构建与
     求解允许单作业 **≤16 tasks / ≤4 节点（16 DCU）**，其余上限与并发
     ≤4 不变。
  3. **任务结束后必须 `scancel` 所有残留作业**，并在 `squeue -u $USER` 确认为空。
     子代理结束时不检查队列是本仓库已发生过的浪费（24 核 × 30 分钟、日志仅 1–3 KB）。
  4. **子代理的任务书必须显式写出上述三条**；没有资源约束的任务书不得派发。
  5. **登录节点**只做限线程（`OMP_NUM_THREADS ≤ 4`）的短命令（≤ 120 秒）
     与**有节制的编译**（`-j8`，不并行铺开重负载；2026-12-07 20:34 用户
     指示编译可放登录节点，无需占用计算节点）；`mpirun`/`srun` 一律进
     调度器。不得终止已在计算节点上运行的编译任务，避免浪费。
  6. 报告机时必须给出：作业数、核数、实际 `Elapsed`。没有这些数字的"已完成"
     视为未报告资源成本。
- **用户设置的监视器是硬性约束（不得自行停止）**：由用户明确要求布防的
  轮询/监视器（Monitor、后台 focus 任务等）**只能由用户的明确指令停止**。
  代理不得以“任务已完成”“暂无新进展”“节省资源”“避免空转”等任何理由
  自行 `TaskStop`、杀死或不再续期。系统对单次监视器有硬到期上限（当前
  Monitor 为 30 分钟），到期后代理**必须立即重新布防**，直到用户明确说停；
  用户未说停而监视器消失即视为违规。新建监视器/续期的命令与间隔以用户
  指定为准（默认 60 s）。

- **平台支持边界**：PyQCU **不支持 macOS**；仅 Torch 后端（`pyqcu.torch`、`pyqcu/` 的 lattice/tools/api 层）在 macOS 上可用。原生 KUPL/CUDA/DCU 后端、原生构建链与 PyPI 产物只面向 Linux（x86_64/aarch64）。因此不得为 macOS 保留 Mach-O 兼容逻辑（`libqcu.dylib` 落位、`install_name_tool`/`codesign` 重链、`otool`/`_dyld_*` 探测），也不得让 `*.dylib` 进入 sdist/wheel 或 `package_data`；发现此类残留按打包缺陷处理，不按平台适配处理。
- **测试源约定**：**性能测试统一点源**（`pyqcu.lattice.point_source`，单时空点、spin/color 全填），因为点源激发全部本征模、迭代次数更多、更接近真实生产且条件固定；**正确性测试在小格点上用「点源 + 随机源」双源**，随机源用于暴露与源无关的实现缺陷。性能数字必须记录源类型、源坐标（默认 `[0,0,0,0]`）与 gauge 身份；点源与随机源的迭代数不可互相比较。
- **性能对比口径**：迭代数与独立真残差是机器无关的强判据，**任何机器之间都必须逐项核对**；墙钟**可以跨机器比较**，但前提是先写明硬件与环境身份（GPU 型号/compute_cap/显存/驱动、CPU 型号/核数、NUMA、编译架构 `sm_XX` 与 cubin/PTX、库 SHA256、`OMP_NUM_THREADS`、CUDA/编译器版本），并在报告中同时给出绝对值与样本统计（warmup 次数、重复次数、median/min/max）。硬件信息缺失的墙钟只能标注为「不可比」，不得据此宣称加速或回退。CPU 与 GPU 不合并成单一加速比。
- **测量结论纪律（2026-12 三次严重实测错误 + NSLS 纠错的硬性教训）**：
  1. **先核对配置与身份再下结论**：任何求解/MG 性能或正确性结论必须逐项核对
     report 的 grid/local_lattice/mg_grid/dof/outer/mu_pre/mu_post/mixed_coarse/
     fine64/atol/source/gauge/kernel SHA 与输入身份；配置不匹配即无效并重跑。
     不得把 raw-point 小 E 固定配置（如 `mg_fgmres_mr_p2m12_E{1,2}_cmi1_grid4444`、
     `dof 12 2`、缺 fine64/mixed-coarse、`PYQCU_MG_GATE_OFF=1`）当“最佳 MG”，
     不得把 `qcu_mg_smallE_*` 假 MG 当多网格。
  2. **MG 数据发布门**：必须 `preconditioner_gate_events==0` 且
     `gate_disabled==False`（日志无 `FGMRES-GATE: preconditioner disabled`）；
     `mu_post>=20` 胜出或 mu8/10 出现数千迭代/门控关闭即视为层级损坏，必须做
     in-run vs 显式历史 cache 同配置 A/B（L24 stout_laplace c128 应 ~51–60 it /
     ~2 s）后才可发布；`null_vector_seconds` 与 `null_vector_total_seconds` 必须
     同量级；汇总必须含独立 `true_final_residual` 与 `final_iterations`（不能只写
     best arm 名或耗时，每 cell 必须展开 outer/mu/dof/mg_grid/nv/cmi/ctol/restart/
     batch/coarse_c64/fine64/tune winner）；`--max-iter` 不得过低（对齐测量用
     5000），solver target 与验收 gate 分离（c64 5e-7/1e-6、c128 5e-9/1e-8）。
  3. **满血 QUDA 口径**：`QUDA_ENABLE_TUNING=1` + `--quda-tuning` +
     `pyquda.init(enable_tuning=True)` 并保留 tuning 证据；`QUDA_ENABLE_TUNING=0`
     的行只能标为 tune-off 历史/其他配置，不得宣称“满血 tuned QUDA”。
  4. **与历史证据矛盾时先查环境**：若新结果与已证实平台数据（L24 BiCGStab ~39 s
     基线；L24 MG 5.813×/5.68×）严重矛盾，先核对配置/输入/网格整除（grid 4 4 1 1
     只能配 mg-grid 2 2 2 2；16 rank 下 mg-grid 4 4 4 4 必须配 grid 2 2 2 2）/
     求解器开关/构建（native+LTO vs generic）/HBM+大页+节点亲和/共享争用（共享
     节点同库可抖动 >50%），不得归因于算法、版本回退或硬件；单次共享节点墙钟
     不得否定已知基线。发现矛盾立即向用户指出，不得静默忽略。
  5. **不得忽略现成经验**：动手前必须读并用对应 `skills/pyqcu-env-*` 与领域
     skill（pyqcu-multigrid/pyqcu-kupl/pyqcu-testing-qcu/pyqcu-benchmark 等）的
     “实测基线/纠错警告”节；别名 buffer 不得当逆矩阵（须 fail-closed）。
     完整证据：`logs/v202612172050.txt`（第三次纠正/v3）、
     `logs/nsls-v20261217.txt` §8、`docs/kunshan_pyquda_pyqucu_benchmark.md`
     头部警示、`skills/pyqcu-env-nsls/references/errors-20261217.md`、
     `skills/pyqcu-kupl/references/errors-20261217.md`。
- **测试**：正式用例只在 `pyqcu.test`（`python -m pyqcu.test --quick`，31 个已声明、默认启用 30 个 tier 0 跨后端
  快速门，随 sdist/wheel 发行）；展开选项（格点/MPI 网格/MG 网格、规范场与源、
  `mass`/`kappa`/`csw`、`solver`/`dslash`、`device`/`threads`、`backend` 的
  `cpu`/`dcu`/`npu` 别名）只改参数与用例筛选，矩阵以 `--list` 为准；`--mode
  list/prepare/prewarm/solve/merge/run/validate` 提供 full-mode 工作台账（row/CSV 可续跑），
  `--threads` 只在 torch runner 应用、KUPL/CUDA runner 仅记录；非正式集成/性能/
  研究测试在 `pyqcu.testing`（仅 checkout，安装用户没有该包）；**不得在 `pyqcu/testing`
  新增正式用例**。非正式套件的函数在 `pyqcu/testing/__init__.py`，
  `pyqcu/testing/*/conftest.py` 手动取消注释要运行的测试。
- **跨后端正确性对照必须走 `pyqcu.test`（硬性）**：任何「后端 A 与后端 B 是否一致」
  的结论——迭代数、真残差、解向量、dslash 输出——**默认且优先**用
  `python -m pyqcu.test --only <tag> --lattice-size ... --lattice-grid ...
  --backend ... --solver ...` 产出，不得先手搓 benchmark 脚本。
  理由：`pyqcu.test` 已有跨后端统一判据（`policy.py` 的 `CRITERIA`）、
  独立真残差重算、SKIP 与 PASS 的严格区分、以及 CSV/JUnit/Markdown 台账；
  手工脚本很容易把「SKIP」读成「PASS」，或把自报残差当成独立验证。
  现成的求解用例是 `<backend>/solve/bistabcg`、`<backend>/solve/cg`，
  dslash 用例是 `<backend>/dslash/{wilson,clover,parity}`，`--list` 为准。
  **只在这些用例确实没有覆盖目标时才写脚本**，并在报告里写明为什么
  `pyqcu.test` 不适用。

  **已知边界（2026-12-08 再次核对）**：`Case.requires` 里的
  `mpi_single_rank` **只是 `--list`/selfcheck 的元数据，不会触发 SKIP**；
  真正产生 SKIP 的是 runner 内的 `_require_single_rank()`。KUPL 的
  `run_solve_bistabcg` 已无该调用（`_localized_prepare` 切分域、
  `_global_solution_residual` 分布式重算、`export_solution` 全局收集），
  因此它在 size>1 时**会直接运行**——只差一次 2/4 rank 实测。CUDA 侧
  `cuda_qcu.py` 当前也未见 `_require_single_rank`，但多 rank 语义未核对。
  旧说明“两个 runner 都在 `_prepare()` 无条件单 rank”已过时。

  要测多 rank 一致性，三条路：
  1. `<backend>/dslash/*` 用例——它们支持分域；
  2. 给 runner 补上全局收集（`h5py` mpio 或 `MPI.Allgatherv`）后重算残差；或
  3. 写专项脚本，但必须显式写明「以单 rank 为基线、多 rank 用解向量相对差判据」，
     并在报告里标注判据来源，不得把 SKIP 当 PASS。
- **CUDA 生产执行拓扑**：一个 Python 进程对应一个 MPI rank、对应一张 GPU/DCU/GPGPU。跨设备并行必须走 MPI 多进程格点分域；生产驱动不得在一个 Python 进程内创建多 GPU worker，也不得让 rank 数超过设备数后把共享设备当作加速路径。DCU/GPGPU 程序遵循同一进程-rank-设备映射。
- **多 GPU 测试专用例外**：`pyqcu/cuda/_multi_gpu.py`（`MultiGpuMultigrid`）是显式 opt-in 的测试/基准驱动，不会在导入 `pyqcu` 时自动构造或启动。它在一个单 MPI rank 进程内用 N 线程分别绑定 N 张设备，每线程执行完整 Legacy MG，不是一次 solve 的跨卡分域；除非任务明确要求多卡一致性或吞吐测试，新 CUDA 程序不得使用。该测试驱动仍须保证每线程独立 `params/argv/set_ptrs`（`_SET_INDEX_` 各自从 0 计数）；Cython 桥的 `nogil` 调用与 pxd 声明规则保持不变。
- **求解器停机语义（dev87 起）**：`applyCloverMultigridQcu` 主循环停机为相对判据 rn²<atol²·‖b__o‖²，且单 rank 每 50 迭代做周期真残差刷新（reliable-update，防 fp32 递推漂移）；多 rank 刷新未启用。
- **Strict Hopper overlap（2026-09-27）**：分布式 complex64 Strict-MG 默认用非阻塞 vector halo 与 local/remote 分区计算；`PYQCU_MPI_OVERLAP=0` 回退原路径。该路径改变 remote-forward 浮点累加顺序，complex128 默认关闭；仅显式 `PYQCU_STRICT_OVERLAP_C128=1` 才启用，且必须以大格真残差/迭代回归为门槛。
- **HDF5 持久化（h5py）**：所有保存/读取走 h5py；`pyqcu/tools/_io.py` 的 `save_tensor_h5`/`load_tensor_h5`（每调用独立 File 句柄，多线程安全）+ MPI mpio 路径（`gridoooxyzt2hdf5oooxyzt`）。null-vector/粗网格算子缓存 `.h5`（单句柄一次写全部 dataset，勿逐 dataset 覆盖重建）。
- **分布式 benchmark 输入**：`pyqcu/testing/qcu/strict/quda_comparison/bench_strict_vs_quda.py::_load_h5_local_array` 在多 rank 下用 h5py mpio 读取 rank slab（gauge/source 为 checkerboard-compressed 尾部轴，null 为 full \(x,y,z,t\)）；不要退回每 rank 全量读取。trace-on 与 trace-off 的 Strict runtime cache identity 相同，formal 编排优先让 trace-on 复用 trace-off cache；显式 `--cache-expect hit` 时 cold 与 warm/steady phase 也应允许同一 cache。

- **顶层生产门面（2026-12-20）**：`pyqcu.mrhs`（别名 `dirac_mrhs`，Torch Legacy-MG）、
  `pyqcu.matvec`（别名 `dirac_matvec`，三端 `torch`/`cuda`/`kupl` 全 Wilson-Clover Dslash）、
  `pyqcu.laplace_matvec`（三端 3D 协变 Laplacian）、`pyqcu.laplace_eigen`（三端多 batch
  Laplacian 本征对）、`pyqcu.stout_smear`（三端多 gauge stout smearing）统一为
  `give -> init -> run -> end` 四段式，引用持有输入/输出列表（可在 init/end 之间换表），
  `*_batch` 必须整除列表长度。实现位于私有模块 `pyqcu/_mrhs.py`、`_matvec.py`、
  `_laplace_matvec.py`、`_laplace_eigen.py`、`_stout_smear.py`，根导出保持可调用类。
  `pyqcu.production` 保留带显式 `_in_<layout>` 的 LIME/HDF5/NPY/eigen/SSEN/tSSEE(TSSEE)/12SC
  生产辅助函数（2026-12-20 扩充到 87 个 lazy root 快捷名：20 原始 + 67 新函数覆盖几何/布局互转/
  QDP-PyQUDA-parity 编码、LIME/HDF5/NPY 读写、本征列表 gather、空间规范场切片、点/墙/随机/
  本征源、旋量基/动量/γ/边界相位/范数/相对误差/文件摘要、perambulator/propagator 读取）；
  相关文档见 `docs/mrhs_shared_setup.md`，QUDA 对照脚本见
  `pyqcu/testing/quda/compare_new_facades.py`，CUDA 生产实测脚本见
  `pyqcu/testing/quda/production_cuda_l24.py`，示例平替脚本见 `refer/sush/runs/*-qcu.py`
  与 `refer/huzc/runs/main_pion_C2-qcu.py`。KUPL 新增 `applyCloverDiracQcu` 薄 ABI 封装
  （复用 `LatticeSet::clover_full_apply`，无新内核）；2026-12-21 KUPL 补齐
  `applyCloverBistabCgMultiRhsQcu`、`applyCloverMultigridPreconditionerInitQcu`、
  `applyCloverMultigridPreconditionerEndQcu`、`applyCloverMultigridMultiRhsQcu`
  融合批量入口，KUPL 符号数 46、CUDA-only 6（物理 prolong/restrict、ACoarseSolve、
  PreconditionerQcu、GroupSolve、BuildTransitionStencil）。CUDA `clover_dslash_single.cu`/`clover_dslash_multi.cu` 补齐 `idx >= lat_xyzt` 尾部线程
  边界检查（小 local 体积非 256 倍数时原缺 guard 会写坏设备内存；2026-12-20 修复并重建库）。
- **Apache/PyQCU 生产规则**：所有新接口与 QUDA 的正确性对照、性能无回退证据归档在
  `logs/v20261220.txt` / `data/tmp/new-facades-compare/comparison.json`；跨实现对照必须
  同时变换源与解的自旋基（`t_dir_V_correct.json` 的 `V`），QUDA `QUDA_KAPPA_NORMALIZATION`
  与 PyQCU `I - kappa D` 直接同标度（matvec/solve 原始相对差 1e-16/求解容差），Laplacian
  比较为 `PyQCU L = 6 × QUDA M`。

## 目录结构

| 路径 | 内容 |
|---|---|
| `pyqcu/` | 公共门面与后端：`api/`（后端无关的配置、结果、能力、资产清单与 Protocol）、`torch/`（Torch/CANN 的 dslash、solver、smear、张量专用 tools）、`lattice/`（公共 gamma/Gell-Mann、SU(3)、源场定义）、`tools/`（公共 MPI/HDF5/env/budget/绘图）、`solver/multigrid/`（三后端统一 MG 选择器）、`solver/krylov/`（Torch 迭代与 CUDA/KUPL 原生整次 solve 的统一 Krylov 选择器）、`cuda/`（Cython CUDA 后端与多卡测试驱动）、`kupl/`（独立 CPU 后端）、`test/`（随包发行的正式快速测试）、`testing/`（非正式集成/性能测试，仅 checkout）、`cann/dtk/maca`（Tensor 兼容层与占位）。顶层 `dslash/`、`smear/`、`solver/`、`tools/` 保留旧导入兼容。 |
| `cpp/cuda/qcu/` | C++ CUDA 后端：`src/`（37 个 .cu 内核）、`include/`（28 个模板头）、`python/pyqcu.h`（C API 52 个入口，须与 `qcu_api.pxd`、`qcu.pxd` 同步）。KUPL 侧 46 个（含 `applyStoutSmearQcu`）；`pyqcu/test/kupl_qcu.py` 的 ABI 门只要求**下界 + KUPL 包含 CUDA 集合**，允许未来单端新增入口，以及共享入口的**可选尾参**扩展（当前唯一豁免：CUDA `applyMultigridBuildStencilLocalQcu` 的 `_null_vectors_left`），不要求两边精确相等；CUDA-only 入口登记在 `cuda_only_names`（`applyMultigridPhysicalProlongQcu`、`applyMultigridPhysicalRestrictQcu`、`applyMultigridACoarseSolveQcu`、`applyCloverMultigridPreconditionerQcu`、`applyCloverMultigridGroupSolveQcu`、`applyMultigridBuildTransitionStencilQcu`） |
| `cpp/kupl/qcu/` | 独立 C++17 MPI+OpenMP CPU 后端：4D rank halo、NUMA/OpenMP 绑定、canonical c64/c128 Wilson/Clover dslash、Wilson/Clover 求解器、3D Laplacian、正确性与吞吐测试 |
| `cpp/{cann,dtk,maca}/qcu/` | 占位 PASS，无实现 |
| `pyqcu/test/` | 正式快速测试端口：`python -m pyqcu.test`（`--list`/`--quick`/`--json`，以及格点/MPI 网格/MG 网格、`--gauge`/`--source`、`--mass`/`--kappa`/`--csw`、`--solver`/`--dslash`、`--device`/`--threads`、`--backend cpu/dcu/npu` 等选项），stdlib-only 导入，随 sdist/wheel 发行；31 个已声明 tier 0 跨后端正确性门（默认启用 30 个，Strict-MG 弃用用例需 `--include-deprecated`；`[8,8,8,16]`、c64、单 rank、无数据文件），不承载性能结论；`--mode list/prepare/prewarm/solve/merge/run/validate` 是 full-mode 工作台账（rows/reports/solutions/caches，`--resume`/`--skip-failed`/`--run-label`），`--threads` 只在 torch runner 应用、KUPL/CUDA runner 仅记录 |
| `pyqcu/testing/` | 非正式测试入口（仅 checkout，`MANIFEST.in` prune、`setup.py` 排除，安装用户没有该包）：`python/`（纯 Python 主套件）、`qcu/`（C++ CUDA 后端）、`kupl/`（CPU 后端 Python ABI/参考差分）、`quda/`、`pyquda/`、`cpu/npu/dcu/gpu/profiler/benchmark/`、`regression/session-2026-08-24/`、`data/`（参考 HDF5）；TileLang 无独立测试目录，按需调用 `pyqcu.testing.test_matmul()` |
| `skills/` | 项目技能库（47 个技能目录：SKILL.md + 简短 AGENTS.md，目录级领域知识文档；目录名一律 `pyqcu-` 前缀；索引与技能表见 `skills/AGENTS.md`） |
| `docs/` | 正式独立文档与指南（`.pdf`/`.tex`/`.md`）：`dims.md`、`env.md`、`install.md`、`examples.md`、`profiler.md`、`ORGANIZATION.md`；提升文档直接位于 `docs/**` |
| `refer/` | 参考实现脚本（`huzc/`、`sush/`、`kunpeng/`）与 `git-rep/` 参考 Git 子库 |
| `logs/` | 当前任务尚未归档的运行记录（JSON/LOG/TSV/TXT/STDOUT 和阶段报告/图表）。阶段报告先进入待 tag 提交，打 tag 后在后续清理提交中删除；张量/cache 实体在 `data/logs/`。 |
| `data/` | 数据、安装与构建产物（`.h5`、`.so`、`.dat`、`.csv`、`.svg` 等）；非文档 Office 文件按 form 本地例外保存在文档资产目录，`data/logs/` 保存从 `logs/**` 提升的张量/cache；`quda-*`、`venv-*`、`p100-*` 作为自包含构建/安装树整体保留 |

## 已知反模式（勿重复）

- `torch.Tensor(<标量>)` 已被新版 PyTorch 移除（TypeError: data must be a sequence）——一律用列表包装 `torch.Tensor([x])`（bug31）
- `tools.norm()` 返回 **float**（内部已 .item()）——二次 `.item()` 会 AttributeError（本会话三踩）
- 复数 `operator*=` 覆盖 `_data.x` 前先使用（lattice_complex.h）
- `cudaMallocAsync` 缓冲大小与内核写大小不匹配
- 裸 `except:` 吞掉 KeyboardInterrupt
- `torch.linalg.inv` 逐点 for 循环（须批量）
- 用对象（如 `self.sitting`）做 truthy 判断
- `nstep>1` 循环内不更新 U（stout）
- `python_requires` 低于 3.8
- 未经 large-lattice（尤其双 P100 c64 \(16\times32\times32\times48\)）收敛回归就重排 coarsest BiCGStab 的全局归约顺序；triple-dot/pipelined 实验曾导致外层 FGMRES 停滞，已回退。
- 在多个长 CUDA 任务并发时忽略 QUDA `cudaHostRegister` mapped ghost-buffer 的瞬时失败；该失败应以同配置有界重试处理，不得修改求解协议或伪造成功。
- CUDA `.cu` 不得显式 `#include <algorithm>`（NVIDIA nvcc + GCC 12.4 libstdc++ 在 `bits/stl_algo.h` 解析失败导致 wheel 构建 `build-nv.sh` 退出 2）；`std::min/max/copy/fill` 可用 `<vector>`/`<string>` 已带入的 `<bits/stl_algobase.h>`。批量一维 kernel 必须使用 grid-stride loop，不能依赖 65535 block 上限截断（曾使 `batch=12` 只能更新前 6 列）。
- `give_wilson`/`give_clover` 把 `kappa` 与 `u_0` 当张量直接相除：默认 `u_0` 留在 CPU，
  调用方只把 `kappa` 放到场设备时就抛
  `Tensor on device cpu is not on the expected device ...`。两者都是标量，必须先
  `float(kappa) / float(u_0)` 再参与运算（见 `docs/torch_backend_layout.md`）。
- 在共享登录节点跑全量 `pytest` 或把分钟级测试挂在后台常驻；`pyqcu.test --quick`
  之外的套件应交给调度器，登录节点只做限线程的短门（见 `skills/pyqcu-testing`）。
- 把驱动报 `status=SKIP` 且 `exit=0` 的行当测量结果：`SKIP` 表示 GPU/QUDA 输入缺失
  （常见根因是源码树没有 in-place CUDA 桥），不能进入对照表、加速比或"两后端相当"的结论。

<!-- form-skill:start -->
## form 格式约定

- 库类型：复杂库。主导语言：C++/CUDA（`cpp/**`）、Python/Cython（`pyqcu/**`、`setup.py`）、Bash（根构建入口和 `skills/**/*.sh`）。
- 文件命名：C++ 头文件、`.cu` 源文件、Python 模块和 Bash 脚本使用小写下划线或既有点划分；语言生态固定名称和上游 vendored 文件保留原名。
- **Agent 规则文件名称（硬性）**：所有目录的 agent 指令文件统一使用 `AGENTS.md`；`AGENTS.md` 是唯一名称，`AGENT.md` 是历史输入错误，不是兼容别名。只存在单数文件时直接重命名为 `AGENTS.md`；同目录双文件并存时，以 `AGENTS.md` 为主文件，完整合并并去重 `AGENT.md` 的有效内容后删除 `AGENT.md`，并同步现行脚本、配置、文档和本地规则中的全部引用。历史日志正文可保留旧路径作为既往证据。
- 函数命名：C++ 对外 C API 使用小驼峰（如 `applyInitQcu`），内部 kernel/helper 使用小写下划线；Python 公共函数和私有函数分别使用 `snake_case`、`_snake_case`。
- 变量命名：宏和编译期常量使用全大写下划线，C++ 宏保留 `_NAME_` 锚点；普通变量使用小写下划线，Python 模块级常量使用全大写下划线。
- 对象命名：C++/Python 类型使用大驼峰，领域缩写作为完整词保留；绑定的 C API 名称必须与 `qcu.pyx`、`qcu.pxd` 和 `pyqcu.h` 同步。
- 顶层目录白名单：`cpp/`、`data/`、`docs/`、`logs/`、`pyqcu/`、`refer/`、`skills/`。根入口文件仅允许 `AGENTS.md`、`.gitignore`、`LICENSE`、`README.md`、`README.zh-CN.md`、`build-nv.sh`、`build-dcu.sh`、`env.sh`、`install.sh`、`setup.py`、`pyproject.toml`、`MANIFEST.in`。
- 测试入口：主套件为 `cd pyqcu/testing && pytest .`；MPI 入口为 `mpirun -np 4 python pyqcu/testing/python/conftest.py`；技能自带 shell 回归保留在对应技能目录，如 `bash skills/pyqcu-tag/tag-chain.test.sh`。
- 功能复现：构建使用 `bash ./build-nv.sh`，Cython 扩展使用 `bash ./install.sh`；纯格式/文档改动至少执行 `bash -n`、相关回归、`git diff --check` 和 `bash skills/pyqcu-form/form-audit.sh`。
- 文档/日志/数据：正式文档在 `docs/**`；当前任务未归档的运行摘要及 `log/json/tsv/csv/txt/stdout/jsonl` 在 `logs/**`。阶段结果先提交并打 tag，随后删除工作区报告副本；历史读取使用 `git show <tag>:<path>`。数据、SVG、构建/安装树和缓存实体在 `data/**`。
- 日志文件名：一律使用紧凑时间戳 `vYYYYMMDD[HH[MM[SS]]].txt`，同名冲突追加 `-2`、`-3`；不得使用 `vYYYY-MM-DD-HH-MM.txt` 一类连字符时间戳格式。
- Git 交付：form 批次按逻辑分组提交，只暂存本任务文件，禁止 `git add -A`/`git add .` 和 force push；推送与开发标签按 tag 技能的 follow 链执行。
- 大文件闸门：任何提交前运行 `${CONFIGURE_ROOT:-$HOME/configure}/skills/form/scripts/form-large-files-check.sh --root "$(git rev-parse --show-toplevel)"`；默认阻止单个新增、修改、复制或重命名文件超过 `10,000,000` 字节，命中时不得提交或推送。
- 本地例外：`data/**` 可跟踪正式证据、构建树和自包含安装树；`logs/**` 可在打 tag 前暂存第一方报告 `.md/.tex/.pdf` 与图表，打 tag 后不得保留 `logs/<tag>/**` 报告副本；`docs/张鑫 508应用测试报告-PyQCU/` 是文档资产保留的解包 Office 资源；`skills/pyqcu-tag/tag-chain.test.sh` 与该技能实现同目录；`refer/git-rep/**`、`refer/huzc/**` 与已存在的上游 vendored/generated 树保留来源名称。
- 历史例外边界：当前本地包装器登记并豁免 `1069` 项既有资产/合法布局 finding（以 `bash skills/pyqcu-form/form-audit.sh` 输出为准）；不得删除、迁移、整体禁用检查或改写排除项来绕过这些历史资产。新增例外必须精确匹配、保留证据并执行审计回归。
- 规则维护：本节是根规则文件中唯一的 `form-skill` 起止标记托管块，由 `/root/configure/skills/form/scripts/form-agents-sync.sh` 更新并执行 `--check`；不得手工制造重复、未闭合标记或绕过同步检查。目标库原有明确约定优先于 form 通用规则。
<!-- form-skill:end -->
