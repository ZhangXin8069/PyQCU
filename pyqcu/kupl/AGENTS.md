# pyqcu.kupl

独立 KUPL CPU 后端的 Python `ctypes` 绑定。

- `qcu.py` 通过 `RTLD_LOCAL` 加载 `PYQCU_KUPL_LIB` 或
  `cpp/kupl/qcu/libqcu.so` 稳定软链接，避免与 CUDA `libqcu.so` 符号冲突；
  50 个 CUDA QCU ABI 名称（CUDA 侧 52 个减去 3 个 CUDA-only 入口）均有 Python 包装和
  CPU 实现（含 `applyStoutSmearQcu`、复用现有 `LatticeSet::clover_full_apply`
  的薄封装 `applyCloverDiracQcu`，以及 2026-12-21 补齐的融合批量入口
  `applyCloverBistabCgMultiRhsQcu`、`applyCloverMultigridPreconditionerInitQcu`、
  `applyCloverMultigridPreconditionerEndQcu`、`applyCloverMultigridMultiRhsQcu`）。
- `multigrid/` 提供统一命名的 `LegacyMultigrid` 与 `StrictMultigrid`，共同使用
  `setup()/solve()/close()`；粗层资产仍通过 `set_ptrs` 按各自协议预绑定。
- `linear_operator.py` / `krylov.py` 提供 compact-Schur Operator 与原生整次 BiCGStab/CG
  driver；禁止逐 Krylov 迭代穿过 Python。
- `define.py` 复用 canonical `params/argv/set_ptrs` 常量；`argv[7]` 为 `csw`。
- `applyMultigridBuildStencilLocalQcu` 与 CUDA 头文件有一个可选尾参之差（CUDA
  的 `_null_vectors_left`，Petrov 专用；KUPL 未实现）。两者同名 `libqcu.so`
  但头文件不可混用：C/C++ 客户端必须按各自头文件编译。
- 新代码优先配合 `pyqcu.cuda.QcuRuntime` 管理 init/end 和空闲槽位。
- 后端能力与限制见 `../../cpp/kupl/qcu/README.md` 和
  `../../skills/pyqcu-kupl/SKILL.md`。
