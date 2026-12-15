# AGENTS.md — pyqcu/testing/simple

本目录包含 QUDA/QCU/KUPL 的最小对照示例与生产求解入口。修改时遵循：

## 入口选择

| 目标 | 入口 |
|---|---|
| pytest 契约测试 | `test_coarse_cache.py`、`mpi/test_mpi_contract.py`；直接传文件或目录 |
| 准备共享输入 | `prepare_case.py` |
| 单次生产冷求解 | `solve_case.py`，`--backend` 取 `cuda`、`quda` 或 `kupl` |
| 重复计时或后端对照 | `compare_*.py`、`compare_three_way.py`；不是 pytest |
| MPI 小格点验收 | `mpi/solve_case.py`；由脚本内部组织和启动 rank |
| 单后端人工示例/格式检查 | `qcu_*.py`、`kupl_*.py`、`quda_*.py`、`check_*.py` |
| 两段式混合精度（c64 预解 + c128 热启动） | `kupl_two_stage.py`（单命令，KUPL）、`torch_two_stage.py`（Torch，`--stage-mg` 可用 LegacyMultigrid 作 stage1） |
| 单次求解真混合精度（可靠更新） | `torch_mixed_bistabcg.py`（c64 sloppy + c128 真残差刷新/收尾，全 c128 基线） |
| 多 RHS（共享一次 setup） | `torch_mrhs.py`（真实 Dirac，Torch）、`kupl_mrhs.py`（原生 KUPL）；`mrhs_cross_check.py` 同 gauge/源交叉验证 |
| 单次求解真混合精度 | `torch_mixed_vcycle.py`（c128 外层 + c64 MG 预条件；`--precond cycle` 是实测加速配置）、`kupl_mixed_mg.py`（KUPL 原生 c128 细 + c64 粗两层，独立真残差与槽位结构证据） |
| Torch parity 多层 MG | `torch_parity_mg.py`（Schur 紧凑层级 vs full-field；两层/三层对照） |
| 跨端混合精度 | `mixed_cross_check.py`（同一 gauge/源：Torch `mixed_bistabcg` vs KUPL `KUPL_CLOVER_MIXED=1` 真混合；或两段式） |
| KUPL autotune | `kupl_tune.py`（同一层级扫 `mu_post`，`pyqcu.tools.tune` 缓存复跑命中） |
| Torch autotune | `torch_tune.py`（同一 c64 层级扫 `(inner_tol, inner_iter)`，缓存复跑命中） |

本目录没有需要手工取消注释的 `conftest*` 入口。带 `main()` 的脚本不是 pytest node，
不要通过 `pytest pyqcu/testing/simple` 期待执行生产求解。推荐命令：

```bash
source ./env.sh
python -m pytest -q pyqcu/testing/simple

python pyqcu/testing/simple/prepare_case.py \
  --lime /path/to/reference.lime --lat 24 24 24 64 --out-dir data/production_L24
python pyqcu/testing/simple/solve_case.py \
  --backend cuda --lat 24 24 24 64 --device cuda:0 --out-dir data/production_L24
python pyqcu/testing/simple/mpi/solve_case.py \
  --backend kupl --lime /path/to/reference.lime --lat 8 8 8 16 \
  --grid 1 4 1 1 --ranks 4 --omp-threads 8
```

需要定位具体 node 时先运行
`python -m pytest --collect-only -q pyqcu/testing/simple`。CUDA/QUDA/KUPL 依赖缺失时应
得到明确 `SKIP` 或后端错误，不得把未执行的生产脚本计为 pytest 通过。

1. 单文件只负责一个功能；共享层按职责拆分：
   `_common.py` 负责兼容门面、路径/默认值、HDF5/JSON 与求解状态；
   `_lime.py` 负责单文件 SciDAC/LIME；`_layouts.py` 负责 QCU/QDP/KUPL/Clover
   布局转换；`_runner.py` 负责子进程、GPU 架构选择与 KUPL 命令构造。
2. 生产与测量分离：`prepare_case.py` 准备输入，`solve_case.py` 做单次冷启动生产
   求解（`.partial` 仅在 PASS 后原子发布），`compare_three_way.py` 只做重复计时；
   已弃用的 `bench_three_way.py` 转发壳已删除，统一使用 `compare_three_way.py`。
3. 默认读写目录为仓库 `data/`，输入路径必须通过 `_common.resolve_path` 解析。
4. QCU/KUPL 的 full 输入排布固定为 `[3,3,4,x,y,z,t]` /
   `[spin,color,x,y,z,t]`；QUDA/QDP
   排布及奇偶压缩必须显式转换，禁止直接 reshape 冒充转换。
5. QUDA clover 使用 `mass` 与 `csw`；QCU 使用 `mass -> kappa`，并把
   `csw` 写入 `argv[define._CSW_]` 后由后端构造 clover。两者的
   onsite 系数均为 `-kappa*csw/8`；LIME 元数据中的 `clovCoeff` 作为
   CLI 未显式指定时的默认值。
6. QCU 普通单操作事务必须保持
   `applyInitQcu -> operation -> applyEndQcu -> _SET_INDEX_ += 1`；新示例优先使用
   `QcuRuntime.call()`/`operation()`。不能在 end 前递增，否则会泄漏当前 `LatticeSet`。
7. 缺少后端依赖时输出可解释的 `SKIP`；不要生成伪造的 `.lime`、日志或收敛结果。
8. 新增 QCU 调用优先使用 `pyqcu.cuda.QcuRuntime`，由它负责 init/end、
   `_SET_INDEX_` 槽位选择和异常清理；不要在新示例中重复样板生命周期。
9. 求解性能只记录后端原生指标；迭代残差历史缺失时留空并注明来源，估算 FLOPs
   必须明确标注模型，不得冒充硬件计数器。
10. 改动后至少运行 `python -m compileall`、相关脚本的 `--help` 和
   `git diff --check`。
11. PyQUDA 求解前必须选择匹配 GPU 架构的 `libquda.so`；simple 对照统一使用
    `QUDA_KAPPA_NORMALIZATION`，与 PyQCU 的 `I-kappa D` 保持同一方程。
12. KUPL 求解走 `pyqcu.kupl.qcu` 的真实 ctypes ABI；输入先经 `_common.py`
    显式转换为 parity-compressed canonical 布局。真残差必须用独立 NumPy
    重构；MG 对照还必须校验 `verifyCloverMultigridQcu` 和同 RHS 的 QUDA 解差。
13. `mpi/solve_case.py` 是小格点 MPI 快速入口：KUPL 使用四维 MPI 分域加
    OpenMP，CUDA 固定为一 Python 进程 = 一 MPI rank = 一 GPU/DCU/GPGPU；
    它接受 LIME 魔数并自动切子体积。`MultiGpuMultigrid` 仅限显式调用的测试/
    一致性/吞吐场景，不得接入生产入口。MPI 启动负责 CPU 绑定时，必须设置
    `KUPL_NUMA_BIND=0`，不得让库再次绑定。
14. 用户文档入口为 `README.md`；完整格式、状态、绑定和排错见
    `USER_GUIDE.md`，逐脚本参数见 `COMMAND_REFERENCE.md`。修改 CLI 或默认值时
    必须同步这三处，MPI 行为同时同步 `mpi/README.md` 与
    `mpi/USER_GUIDE.md`。

## perambulator（2026-12-04）

- `perambulator_case.py --backend quda` 的求解已改为**逐 slot `invert`**，
  与正式 `pyqcu.test._quda_child._solve` 同一单场 API；`invertMultiSrc` 在本
  build 上对 perambulator 源没有更好的一致性证据，保留会引入第二个未验证路径。
- 已验证：正式 `quda/solve/bistabcg` 在 csw=0 与 csw=1.160587196 下 PASS
  （7.07e-09，c128 8x8x8x16）；正式 child 在 perambulator gauge/源上
  `D(Sx)-S b = 4.036e-11`。
- **已闭合（2026-12-07）**：历史上 8x8x8x16、ne=1、源 t=0、t=-1 的 P 比
  QUDA 小 ~0.75%（总 rel 8.58e-03）。根因是 `perambulator_case.py` 在
  `make_clover` **之前**把 t 方向最后一个 link 乘了 -1，而且每个 rank 都翻
  本地最后一个 t link；PyQUDA 的 `loadCloverQuda` 明确强制 `QUDA_PERIODIC_T`
  （`pyquda/dirac/general.py:601`），Clover 必须用周期规范场构造，反周期只
  作用于 dslash。修复为：保持 U 周期、把 `boundary_phase=(1,1,1,-1)` 传给
  `dslash.operator`。复核（作业 75172860，随机 gauge sigma=0.12，ne=1，
  源 t=0，c128，t=-1）：P 逐点相对差 **1.192e-09**，Tr_s 1.330e-09，
  ‖P‖ 比 1.000000000，奇异值谱 5.264e-10，diag 2.534e-11，全部 PASS；
  排序本征谱 1.9e-2 是非正规矩阵的本征值条件数放大，不是算符差异
  （点值与奇异值同时到 1e-9）。2 rank（作业 75176617，grid 1×2×1×1）同样
  P 逐点 1.192e-9；多 rank 必须让 `PYQCU_PROCESS_GRID` 与 `--grid` 一致，
  否则 `tools.give_grid_size()` 的自动分解（2 rank → (1,1,1,2)）会被
  `perambulator_case.py` fail-closed 拒绝。
