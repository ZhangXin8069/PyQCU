# 换 base 环境 / 换全新 conda env 能否绕开 UCX 的 abort？

> 本文是 [`../SKILL.md`](../SKILL.md) 的配套材料，2026-12-03 04:0x 实测。
> 结论：**不能**。真正的开关是 `UCX_MODULES` / `OMPI_MCA_pml`（见 SKILL.md
> 「✅ 已修复」节），与用哪个 Python 环境无关。
>
> 作业：`74783020`、`74783628`、`74783659`、`74783691`、`74783709`、
> `74783730`、`74783747`（节点 `c06r2n07` / `c10r3n05`）。
> 脚本：`data/tmp/slurm/mpi-env-{probe-base,matrix,matrix2,final,d,cross,ucxmod}.sbatch`。


> 本文回答一个很自然会问的问题：**既然 `import mpi4py` 会 abort，那换个环境是不是就好了？**
> 结论是**不能**。换环境既不必要也不充分；真正的开关是 `UCX_MODULES` / `pml`
> （见 [`../SKILL.md`](../SKILL.md)「✅ 已修复」节）。下面是实测证据，避免以后再花时间重试这条路。
>
> 全部作业：`74783020`、`74783628`、`74783659`、`74783691`、`74783709`、`74783730`、`74783747`
> （节点 `c06r2n07` / `c10r3n05`）。脚本在 `data/tmp/slurm/mpi-env-*.sbatch`。

## A. base 与 `$PYQUDA_VENV` 共用**同一套** MPI 栈（这是关键前提）

| 项 | base（`$HOME/miniforge3/bin/python`） | `$PYQUDA_VENV`（`venv-torch`） |
|---|---|---|
| Python | 3.10.11 | 3.10.11（`include-system-site-packages = true`） |
| mpi4py | **4.1.2** | **4.1.2 —— 同一个文件**，见下 |
| `mpi4py.MPI` 扩展 | `$HOME/miniforge3/lib/python3.10/site-packages/mpi4py/MPI.cpython-310-x86_64-linux-gnu.so` | **完全相同路径**（venv 内**没有**本地 mpi4py） |
| 上述 `.so` 的 md5 | `9301b561012953523a5ab1a8a157f735` | 同左 |
| `MPI.Get_library_version()` | `Open MPI v5.0.11`（`rattler@cd3627747249`） | `Open MPI v5.0.11`（同一条） |
| `ldd` 的 `libmpi.so.40` | `$HOME/miniforge3/lib/libmpi.so.40.40.8` | 同左 |
| `ldd` 的 `libucp.so.0` / `libuct.so.0` | `$HOME/miniforge3/lib/`（UCX **1.22.0**） | 同左 |
| conda 包 | `openmpi-5.0.11-hee33aa4_1`、`ucx-1.22.0-h0b9aa6c_1` | 不装包，全靠 base |

`ls $PYQUDA_VENV/lib/python3.10/site-packages/ | grep -i mpi` → **空**。
所以「venv 的 MPI 构建有问题」这个假设**不成立**：venv 根本没有自己的 MPI 构建，
两个解释器跑的是同一份 `libmpi` + 同一份 `libucp` + 同一个 `libuct_cuda.so`。

**由此可推断（且已实测证实）**：换 base 与换 venv 的结果必然一致 —— 事实也确实一致。

## B. 计算节点的判定矩阵（同一节点、同一时刻，`--gres=dcu:1`）

「+stub」= 把 `/public/software/compiler/dtk-25.04.2/cuda/cuda/lib64`（DTK 的
`libcuda.so.1` 桩）放进 `LD_LIBRARY_PATH`，即复现崩溃的最恶劣条件；
「no stub」= 该目录不在 `LD_LIBRARY_PATH` 里。

| 解释器 | `+stub` `pml=ucx` | `+stub` `pml=ob1` | `no stub` `pml=ucx` |
|---|---|---|---|
| base python | ❌ `rc=134` ABORT | ✅ `rc=0` | ✅ `rc=0` |
| venv python | ❌ `rc=134` ABORT | ✅ `rc=0` | ✅ `rc=0` |
| 新 env A（openmpi 4.1.6） | ❌ `rc=134` ABORT | ✅ `rc=0` | ✅ `rc=0` |
| 新 env B（mpich 5.0.2） | ❌ `rc=134` ABORT | —（无 `pml`） | ✅ `rc=0` |

四行里 **base 与 venv 逐格完全相同**，这就是 A 节的直接后果。
abort 的完整堆栈（base python，与技能开头记录的一致）：

```text
[ERROR] CUdevice_attributeTohipDeviceAttribute, para: 124
libcuda.so.1(cuDeviceGetAttribute+0xca)          ← DTK 兼容层桩
libuct_cuda.so.0(uct_cuda_copy_md_is_dmabuf_supported+0x3f)
libuct.so.0(uct_md_open) → libucp.so.0(ucp_init_version)
libmpi.so.40(mca_pml_ucx_open) → ompi_mpi_instance_init → MPI_Init_thread
```

**决定性结论：换成 base 环境，`import mpi4py` 一样 abort。**
不是 venv 的 MPI 构建问题，也不是"DTK torch 污染了进程"的问题 ——
纯 `base python` + 只 `import mpi4py`（不碰 torch、不碰 pyquda）就够崩。

## C. 全新 conda env 的实测结果（两个都试了）

#### C1. `data/tmp/venv-mpi-test` —— 先 openmpi 5.0.11，再钉到 4.1.6

建环境的命令（登录节点，线程已限）：

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MAMBA_ROOT_PREFIX=$HOME/miniforge3
$HOME/miniforge3/bin/mamba create -y -p data/tmp/venv-mpi-test -c conda-forge \
    python=3.10 openmpi mpi4py numpy
```

**重要：不装 `ucx` 做不到。** conda 的 openmpi 强制把 ucx 拉进来：

| 阶段 | 解析结果 |
|---|---|
| 初次 `create` | `openmpi 5.0.11 hee33aa4_1` + **`ucx 1.22.0 h0b9aa6c_1`**（与 base **同 build**） |
| 之后 `mamba install "openmpi=4.1.6"` | `openmpi 4.1.6 hc5af2df_101`，但 `ucx 1.22.0` 仍在（被 `ucc-1.9.0` 依赖：`ucx >=1.22.0,<1.22.1.0a0`） |

钉到 4.1.6 后 mpi4py 扩展到 `libucp` 的链接**消失了**（`ldd` 只剩
`libmpi.so.40` / `libopen-rte.so.40` / `libopen-pal.so.40` / `libz.so.1`），
这是它与 base 唯一实质差别：

| 项 | 值 |
|---|---|
| python | 3.10.22（`h267e890_0_cpython`） |
| mpi4py | 4.1.2（`py310h42af892_100`） |
| OpenMPI | **4.1.6**（`hc5af2df_101`，`Open MPI v4.1.6 ... conda@a8b5c2e64a2a`） |
| `libmpi.so.40` | `data/tmp/venv-mpi-test/lib/libmpi.so.40.30.6` |
| mpi4py 扩展 NEEDED | `libmpi.so.40`、`libopen-rte.so.40`、`libopen-pal.so.40`、`libz.so.1`（**无 `libucp`**） |
| 残留 | `ucx 1.22.0`、`ucc 1.9.0`、`libfabric 2.5.0`（**装着但不被 mpi4py 链接**） |
| `mca_pml` 插件 | `mca_pml_ucx.so` **仍在** `lib/openmpi/` 里（需要 `libucp`/`libuct`） |

**结果：带 stub 时仍然 `rc=134` abort**（`pml=ucx` 走了 `mca_pml_ucx.so`）。
`pml=ob1` 时 ✅ `rc=0`；`srun --ntasks=4` 干净条件下 ✅ 4/4 `MPI_INIT_OK`。
所以 **4.1.6 不比 5.0.11 好**：abort 的触发点是 UCX 的 cuda 模块，与 OpenMPI 主版本无关。

#### C2. `data/tmp/venv-mpich-test` —— MPICH（想彻底不要 UCX）

```bash
$HOME/miniforge3/bin/mamba create -y -p data/tmp/venv-mpich-test -c conda-forge \
    python=3.10 mpich mpi4py numpy
```

| 项 | 值 |
|---|---|
| python | 3.10.22 |
| mpi4py | 4.1.2（`py310hc07422d_100`） |
| MPI | **MPICH 5.0.2**（`h76636b3_1`），`libmpi.so.12` |
| 残留 | **仍然有 `libucp.so.0` / `libucs.so.0`** —— 通过 `libfabric` 链进来 |

**结果：带 stub 时还是 `rc=134` abort**（`srun --ntasks=2` 两个 rank 各崩一次，
`para: 124` 一模一样）。MPICH 也躲不开，因为 UCX 是被 `libfabric` 拖进来的，
而 `libuct_cuda.so` 的 `DT_NEEDED` 里有 `libcuda.so.1`，
一旦 DTK 桩进了 `LD_LIBRARY_PATH` 就会被解析到。

## D. 唯一真正有效的开关不是"环境"，是 UCX 的模块/PML 选择

同一台 `c10r3n05`、同样注入 DTK 桩（`74783747`）：

| 措施 | 结果 |
|---|---|
| `UCX_MODULES=-cuda`（**base / venv / 新 env A 全部如此**） | ❌ `rc=1`：`No components were able to be opened in the pml framework.` |
| `UCX_MODULES=all,-cuda` | ❌ `rc=134` abort（减法不生效，与本技能上文一致） |
| **`UCX_MODULES=cma,ib,rdmacm`** | ✅ `rc=0` `MPI_IMPORT_OK` |
| **`OMPI_MCA_pml=ob1` + `OMPI_MCA_btl=self,vader,tcp`** | ✅ `rc=0` `MPI_IMPORT_OK` |
| **新 env B（MPICH）+ `UCX_MODULES=-cuda`** | ✅ `rc=0`，`libuct_cuda` 加载数 **0** |

⚠️ **这里发现一处与上文「✅ 已修复」节不符的实测**：在本组作业（`LD_LIBRARY_PATH`
最前面就是 DTK cuda 桩目录）里，`UCX_MODULES=-cuda` 让**所有可选模块都不加载**，
于是 `pml_ucx` 找不到任何可用传输，报
`No components were able to be opened in the pml framework` 并 `rc=1`
（**不是 abort，但也跑不起来**）。而 `UCX_MODULES=cma,ib,rdmacm`（保留正项）与
`pml=ob1` 都是 `rc=0`。

这**不否定**「✅ 已修复」节的结论（那组作业的 `LD_LIBRARY_PATH` 不含 stub，
`UCX_MODULES=-cuda` 下 `self`/`tcp` 内存域仍可用，所以 PASS），
但说明 `UCX_MODULES=-cuda` 的可用性**依赖 `libuct_cuda` 是否本来就能解析**：
- stub 不在 `LD_LIBRARY_PATH` → `-cuda` 可用（技能主推路径，正确）；
- stub 在 `LD_LIBRARY_PATH` → `-cuda` 会把 pml 饿死，应改用
  `UCX_MODULES=cma,ib,rdmacm` 或 `OMPI_MCA_pml=ob1` 兜底。

**跨节点的稳健写法（本任务实测）**：

```bash
export UCX_MODULES=cma,ib,rdmacm     # 精细版，保留 IB，禁 cuda
# 或（单节点最省事、已验证 rc=0）：
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
```

## E. 若确实要用新 env：完整规格与可用性评估（D 项）

新 env A 本身**能**承载 DTK torch 与 PyQUDA，但需要手工拼 `PYTHONPATH`：

```bash
NEW_PY=data/tmp/venv-mpi-test/bin/python
VENV_SP=$HOME/quda-build/venv-torch/lib/python3.10/site-packages
BASE_SP=$HOME/miniforge3/lib/python3.10/site-packages

export PYTHONPATH="$VENV_SP:$BASE_SP"          # ② 补 typing_extensions 等纯 py 包
export LD_LIBRARY_PATH="$HOME/quda-build/openssl11/lib:$LD_LIBRARY_PATH"   # ① libssl.so.1.1
export OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp
```

实测（作业 `74783709`，节点 `c06r2n07`，`--gres=dcu:1`）：

```text
libcuda.so.1 -> <none>          ← 干净条件，未注入 DTK 桩
MPI_OK
TORCH_OK version=2.1.0 hip=5.7.24164 cuda_avail=True devcount=1
NPY_OK 1.26.4 from_numpy= (3,)
DEVNAME Z100SM
```

要点：
1. **只加 `$VENV_SP` 不够**：`import torch` 会 `ModuleNotFoundError: No module named
   'typing_extensions'`（该包在 base 的 site-packages 里，新 env 没有）。
   必须把 `$BASE_SP` 也加到 `PYTHONPATH` **尾部**。
2. 必须前置 `openssl11/lib`（DTK torch 2.1.0 缺 `libssl.so.1.1`），这是技能第 7 条硬约束。
3. `numpy` 会自动用 venv-torch 那份 **1.26.4**（`$VENV_SP` 在 `PYTHONPATH` 里优先），
   `torch.from_numpy` 正常 —— 不需要在新 env 里再降级 numpy。
4. `pyquda 0.10.54` 实际来自 **base**（`$HOME/miniforge3/.../pyquda/__init__.py`），
   新 env 自己没装。这对 import 够用；要装自己的扩展得额外 `pip install`。
5. **收益为零**：能做的每件事 base/venv 都能做，且需要更多手工变量。
   **不建议为绕 UCX 建新 env。**

## F. 结论（写作业时照这个来）

1. **换 base、换 venv、换 openmpi 4.1.6、换 MPICH —— 四条路都不解决 abort。**
   根因在 UCX 的 `libuct_cuda` 与 DTK 的 `libcuda.so.1` 桩，与环境无关。
2. **不要**再花时间在"哪个环境能绕开"上。正确做法是上文「✅ 已修复」的
   `UCX_MODULES` / `pml` 开关。
3. 遇到 `UCX_MODULES=-cuda` 反而报 `No components were able to be opened in the
   pml framework` 时，改用 `UCX_MODULES=cma,ib,rdmacm` 或 `OMPI_MCA_pml=ob1`
   （两者在本任务实测均 `rc=0`）。
4. `import mpi4py` 的判据**必须**在 `LD_LIBRARY_PATH` 含 DTK cuda 桩的条件下测过才算数；
   干净条件下它本来就能过（这一点曾被误读成"base 环境没问题"）。
