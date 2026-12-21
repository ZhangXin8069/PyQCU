# PyQCU 安装与构建

从仓库根初始化环境并构建。CUDA、DCU 和纯 KUPL 使用不同安装入口：

```bash
source ./env.sh

# CUDA QCU，需要匹配的 NVIDIA CUDA toolkit
bash ./install.sh cuda

# AMD DCU/DTK，需要匹配的 ROCm/HIP 和 nvcc-compatible compiler
QCU_DCU_CUDA_COMPILER=/path/to/dtk/nvcc bash ./install.sh dcu

# 纯 KUPL CPU QCU，不编译 CUDA/Cython 扩展
bash ./install.sh kupl
```

- `install.sh cuda` 调用 CUDA native build 并原地构建 Cython 扩展。
- `install.sh dcu` 使用 `cpp/cuda/qcu/make-dcu.sh` 和
  `CMakeLists-dcu.txt` 构建 DCU 兼容库，再构建同一个 Cython bridge。
- `install.sh kupl` 只构建 `cpp/kupl/qcu`，不查找 `nvcc`，也不创建
  `pyqcu.cuda.qcu`。
- CUDA 架构必须在 `libqcu.so` 中实际存在；正式 benchmark 应记录架构请求值、
  `libqcu.so` 路径与 SHA256。

`source ./env.sh` 会把当前仓库置于 `PYTHONPATH` 首位，并导出可覆盖的
`PYQCU_CUDA_LIB`、`PYQCU_DCU_LIB` 和 `PYQCU_KUPL_LIB`。批处理作业应在计算进程内
重新 source，避免继承旧 `PyQCU-test*` 安装路径。

纯 KUPL 的安装、旧版 PyTorch 兼容、测试、生产运行、Multigrid、升级和故障排查见
[`kupl_only_deployment.md`](kupl_only_deployment.md)。

DCU 的编译器预检、构建、ROCm/HIP 验证、测试和生产限制见
[`dcu_build_backend.md`](dcu_build_backend.md)。

## KUPL CPU 后端

The independent MPI+OpenMP backend does not require CUDA:

```bash
KUPL_ENABLE_NATIVE=OFF KUPL_ENABLE_LTO=OFF bash ./install.sh kupl
ctest --test-dir cpp/kupl/qcu/build --output-on-failure
```

只构建 native 库和测试程序时可运行 `bash cpp/kupl/qcu/make.sh`；
`make.sh --check` 只检查构建变量，不写文件。

Python uses the same flat ABI through `pyqcu.kupl.qcu`:

```bash
python -m pytest -q pyqcu/testing/kupl
```

`source ./env.sh` defaults `PYQCU_KUPL_LIB` to the stable
`cpp/kupl/qcu/libqcu.so` symlink. Set an absolute override only when deliberately
selecting a library outside the current checkout/build selection.

`PYQCU_BUILD_BACKEND=kupl` 会让 `setup.py` 完全跳过 CUDA Cython 扩展。无 CUDA
toolkit 的节点不得使用默认 `cuda` 后端，也不应把 `PYQCU_SKIP_NATIVE_BUILD=1`
当作纯 KUPL 模式。

鲲鹏/HMPI、NUMA、片上内存和 OpenMP 放置请继续阅读
[`kupl_kunpeng_guide.md`](kupl_kunpeng_guide.md)。可部署的通用构建使用
`-DKUPL_ENABLE_NATIVE=OFF`；目标节点性能构建可显式启用
`-DKUPL_ENABLE_NATIVE=ON -DKUPL_ENABLE_LTO=ON`。

### MPI 运行时必须与 mpi4py 的 MPI 一致（HPC-X 前缀污染）

**症状**：多节点 `MPI_Allreduce` 返回 `MPI_ERR_OTHER`（rc=16），单节点
正常；KUPL 求解器会把失败的归约读成 0，表现为跨节点 `iterations=0`、
残差等于初始值（2 节点 L8 solve 实测 `iterations=0`、`4.94e-1`）。

**根因**：DTK 模块导出 `OPAL_PREFIX`/`OMPI_HOME`/`MPI_HOME`/
`OMPI_MCA_pml`/`OMPI_MCA_btl` 指向 HPC-X Open MPI 4.1，而进程内实际
加载的是 conda-forge Open MPI 5.0.11（同一 `libmpi.so.40` soname；
mpi4py 与 CUDA/KUPL `libqcu.so` 都链接它）。4.1 的 install prefix 与
pml 选择会让 5.0 的跨节点集合通信失败。

**规则**：`source ./env.sh` 在检测到 `$CONDA_PREFIX/lib/libmpi.so` 且
`OPAL_PREFIX != CONDA_PREFIX` 时 unset 上述变量，并显式导出
`OMPI_MCA_pml=ob1`、`OMPI_MCA_btl=self,sm,tcp`（仅 unset 的裸 conda 默认
会让 4-rank CUDA MG L32 FGMRES 1 iter/NaN；2026-12-15 修复与单节点 L32
PASS、2 节点 Allreduce 探针见 `logs/v202612151817.txt`）。作业脚本在
source `~/env.sh` 与仓库 `env.sh` 之后应确认 `OPAL_PREFIX` 为空且
`OMPI_MCA_pml=ob1`。重建 native 库也要在干净的 MPI 环境配置，否则 CMake
会锁定 HPC-X 4.1 的编译器与头文件：

```bash
cd cpp/kupl/qcu && rm -rf build
env -u OPAL_PREFIX -u OMPI_HOME -u MPI_HOME -u OMPI_MCA_pml \
    PYQCU_BUILD_JOBS=16 bash make.sh
```

**验收**：`ldd build/libqcu.so | grep mpi` 指向 `$CONDA_PREFIX/lib`；
2 节点作业中设置 `KUPL_DEBUG_SOLVE=1` 后 `COMM_DEBUG` 首行为
`probe_rc=0`。集合通信失败本身也不再静默：`global_norm2` 会打印
`PYQCU::KUPL::MPI_ERROR`。

## QUDA/PyQUDA 运行时

The simple PyQUDA examples preload the repository-local
`data/quda-sm70-install/lib/libquda.so` when present. `env.sh` also places that
installation before stale global QUDA libraries. Set `QUDA_INSTALL` explicitly
to select another architecture or precision build:

```bash
export QUDA_INSTALL=/absolute/path/to/quda-install
source ./env.sh
python pyqcu/testing/simple/quda_bistabcg.py --help
```

The selected library must contain a CUDA architecture compatible with the
active GPU, and its QUDA ABI must match the installed PyQUDA extension.

只有 `data/quda-sm70-install` 与 `data/quda-double-install` 是默认候选，且必须实际
存在：`env.sh` 只检查 `data/quda-sm70-install/lib/libquda.so`，不按 GPU 型号自动
改选。仓库同时保留 `data/quda-a100-install` 时，它**不会**被自动选中——需要显式
指定：

```bash
export QUDA_INSTALL=$PWD/data/quda-a100-install
source ./env.sh
python -c "from pyqcu.testing.simple._common import configure_quda_runtime as c; print(c(preload=False))"
```

该行打印 `None` 表示两个默认候选都不存在。此时 `quda_bistabcg.py` 等驱动报
`{"status": "SKIP", "reason": "PyQUDA/CUDA unavailable"}` 并 `exit=0`——那是
**输入缺失**，不是数值 FAIL，也不能写成“QUDA 与 CUDA 性能相同”。

### 安装 PyQUDA 时必须绑定同一棵 QUDA 树

`pip install PyQUDA` 的 wheel 不带 Cython 扩展，源码构建才生成 `pyquda/quda*.so`，
而该扩展由 `QUDA_PATH` 决定链接哪一棵 QUDA 树。构建期的 `QUDA_PATH` 还会被写进
扩展的 RPATH，所以**装完之后换 QUDA 树不会自动生效**：

```bash
export QUDA_PATH=$PWD/data/quda-a100-install     # 必须与运行期一致
python -m pip install --no-build-isolation --no-deps "PyQUDA==0.10.54"
python -m pip install --no-deps "pyquda-utils==0.10.54.post0"   # 提供 core 层
```

版本必须成对：`pyquda` 与 `pyquda-utils` 的主次版本相同（当前 `0.10.54` /
`0.10.54.post0`）。`pyquda_utils` 提供 `core.LatticeInfo`、`core.getWilson`、
`core.getClover`，而 `simple/*.py` 的新 API 路径依赖它们；缺它会退化成
`ImportError`。

历史遗留的 `~/lib/PyQuda-master` 是 **0.3.2**，没有 `pyquda.dirac`、也没有
`LatticeInfo`。它一旦留在 `PYTHONPATH` 上就会遮蔽已安装的 wheel，表现为
`ModuleNotFoundError: No module named 'pyquda.dirac'` 或
`pyquda.core has no attribute LatticeInfo`。安装 0.10.x 后应把该路径从
`PYTHONPATH` 移除；只有需要 `_solve_case_old()` 的 0.3.x 兼容路径时才显式指回去。
注意 `sbatch` 会继承提交者 shell 的环境，所以作业脚本里要先 `unset PYTHONPATH`
再 source 环境，否则旧路径会在计算节点上重新生效。

### 精度位必须覆盖 PyQUDA 的默认组合

`QUDA_PRECISION` 是位掩码：`quarter=1`、`half=2`、`single=4`、`double=8`。
本仓库的 QUDA 树都是 **`12`（single + double，没有 half）**，而 PyQUDA 的默认
`"invert"` 精度组把 sloppy / precondition 槽设为 `HALF`，于是 `loadGauge` 直接中止：

```text
ERROR: QUDA_PRECISION=12 does not enable 2 precision
```

两种解法，任选其一：

1. 在驱动里把五个槽全部钉到编译进库的精度（本仓库采用这一条，见
   `simple/quda_bistabcg.py` 的 `setPrecision` + `gauge_param.cpu_prec`）；
2. 换一棵 `QUDA_PRECISION=14`（half + single + double）的 QUDA 树重新构建 PyQUDA。

第 2 条在本机实测不可用：`~/lib/quda-develop/build` 是 `14`，但它是 QUDA develop
分支，头文件与 PyQUDA 0.10.54 的 `.pxd` 不兼容（`QudaFermionSmearType is not a type
identifier`），Cython 编译直接失败。因此**用仓库的 `QUDA_PRECISION=12` 树 + 驱动内
钉精度**是当前可行路线。

`cpu_prec` 也要显式设置：PyQUDA 用它决定 QDP 序 gauge 输入的元素类型，默认的 CPU
double 与 device 精度组合不一致时同样会错位。

验证安装与绑定是否一致（需要 GPU）：

```bash
ldd "$(python -c 'import pyquda,pathlib;print(pathlib.Path(pyquda.__file__).parent/"quda.cpython-311-aarch64-linux-gnu.so')")" | grep quda
python -c "import pyquda; pyquda.init(grid_size=[1,1,1,1], latt_size=[8,8,8,16], backend='torch', backend_target='cuda', enable_nvshmem=False); print('init OK')"
```

端到端冒烟用规范驱动，不要另写脚本：

```bash
python pyqcu/testing/simple/quda_bistabcg.py --lat 8 8 8 16 --mass 0.05 \
  --csw 1.160920226 --tol 1e-6 --max-iter 500 --warmup 0 --repeats 1 \
  --report r-quda-identity.json
```

期望 `status=PASS` 且 `true_residual` 在 `atol` 量级；本机 A100-PCIE-40GB 实测
30 iterations、`1.36e-07`。

## 2026-12-21 CUDA 打包构建修复（NVIDIA nvcc + GCC 12.4）

cu 文件不再显式 `#include <algorithm>`：NVIDIA nvcc 解析 GCC 12.4 libstdc++
的 `bits/stl_algo.h` 会报 `expected a ";"` 导致 `build-nv.sh`/pip 构建退出 2；
当前代码仅使用由 `<vector>`/`<string>` 经 `<bits/stl_algobase.h>` 带入的
`std::min/max/copy/fill`。`cpp/cuda/qcu/CMakeLists-nv.txt` 同步固定
`CMAKE_CUDA_STANDARD 11`。该修复包含在 PyPI `pyqcu-0.4.0` 及之后版本中；
本地 DTK 25.04.2 构建已通过。**已知缺口（0.4.0）**：NVIDIA GPU 上 CUDA 构建
仍会在 `cpp/cuda/qcu/include/multigrid_quda_setup.h` 处失败——其 float 舍入
辅助函数使用 DTK/AMDGPU 专用 inline asm（`v_mul/add/sub/fma_f32` 与 `"v"`
约束），nvcc 报 `error: unknown asm constraint letter 'v'`（退出 2），
`pip install` 会回退为 KUPL-only wheel；修复（平台宏隔离到 DTK，NVIDIA 走
`__fmul_rn/__fadd_rn/__fsub_rn/__fmaf_rn`）待下一版本，详见
`logs/v20261222.txt` §9。
