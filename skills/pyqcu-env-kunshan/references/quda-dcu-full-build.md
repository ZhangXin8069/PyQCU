# 昆山 DCU 下 QUDA（满血配置）的构建树记录

本文记录 `/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac` 中
DCU（Hygon Z100SM / gfx906）QUDA 共享安装的配置、脚本、源码补丁、
产物指纹与"满血"边界，供复现和排错。**该目录是只读共享树，不要在
其中修改/重编；需要重建时复制到 `data/**` 下的独立工作树。**

本文信息来自 2026-12-15 对树的只读检查；运行时证据见
`skills/pyqcu-env-kunshan/SKILL.md` 与
`docs/kunshan_pyquda_pyqucu_benchmark.md`。

## 1. 目录与身份

| 项 | 值 |
|---|---|
| 根 | `/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac` |
| QUDA 源码 | `quda/`（git remote `https://github.com/lattice/quda.git`；HEAD `c8e10c3cb`，`git describe` = `devel-pre-merge-1-25-22-4551-gc8e10c3cb-dirty`；版本串 `1.1.0 (d615172-dirty)`） |
| 构建目录 | `build/quda-mpi-gfx906/` |
| 安装目录 | `install/quda-mpi-gfx906/` |
| 库 | `install/quda-mpi-gfx906/lib/libquda.so`，354,781,096 B，sha256 `904e2acb6310c4c68a37c8af8f266a3ebfd8411fd9ba36ca0ad886c1bca3b78e`，版本串 `1.1.0-d615172-dirty-gfx906` |
| 测试库 | `install/quda-mpi-gfx906/lib/libquda_test.so`（2,905,792 B） |
| 测试程序 | `install/quda-mpi-gfx906/bin/`（`invert_test`、`dslash_test`、`eigensolve_test`、`clover_force_test` 等，`QUDA_BUILD_ALL_TESTS=ON`） |
| CMake 配置 | `install/quda-mpi-gfx906/lib/cmake/QUDA/{QUDAConfig.cmake,QUDATargets.cmake,QUDAConfigVersion.cmake,find_target_hip_dependencies.cmake}` |
| 头文件 | `install/quda-mpi-gfx906/include/`（含 Eigen 3.4.0） |

**已安装库的编译环境（以 `build.log` 与 `readelf -d` 为准）**：
DTK **25.04.4**（`/public/software/compiler/rocm/dtk-25.04.4/llvm/bin/dcc`，
Clang 17.0.0，C++ 编译器同目录 `clang++`）、HPC-X MPI 2.11.0/gcc-7.3.1
（`/opt/hpc/software/mpi/hpcx/v2.11.0/gcc-7.3.1`）、devtoolset-7、
CMake 3.23.3、x86_64、GPU 架构 **gfx906**。

`readelf -d libquda.so` 的 RUNPATH：
```
/opt/hpc/software/mpi/hpcx/v2.11.0/gcc-7.3.1/lib:/opt/hpc/software/mpi/hwloc//lib:/usr//lib:/opt/rh/devtoolset-7/root/usr/lib64:/opt/rh/devtoolset-7/root/usr/lib:/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906/lib:/public/software/compiler/rocm/dtk-25.04.4/hip/lib:/public/software/compiler/rocm/dtk-25.04.4/lib
```
NEEDED：`libhiprand.so.1`、`librocrand.so.1`、`libhipblas.so.2`、
`librocblas.so.4`、`libhipfft.so.0`、`libgalaxyhip.so.5`、
`libmpi.so.40`、`libstdc++.so.6`、`libgcc_s.so.1`、`libc.so.6`。

> **重要陷阱（2026-12-15 检查）**：当前
> `build/quda-mpi-gfx906/CMakeCache.txt`（Jul 29 重配）里的编译器是
> **DTK 26.04**（`/public/software/compiler/rocm/dtk-26.04/llvm/bin/dcc`），
> `AMDGPU_TARGETS` 是 `gfx906;gfx926;gfx928;gfx936;gfx938`；而**已安装的
> `libquda.so`（Apr 2）是 `build.log` 的 DTK 25.04.4 + 单 gfx906 构建**，
> RUNPATH 也钉在 dtk-25.04.4。重配/重编时不要误用当前 cache：先加载
> `compiler/dtk/25.04.4` 模块并显式传 `-DQUDA_GPU_ARCH=gfx906`，或在
> 干净的新构建目录里配置；否则会生成与运行栈不一致的新库。

## 2. 构建脚本（原样）

`build.sh`（根）：
```bash
#!/usr/bin/env bash

SHARED_LIBS=ON
CPU_ARCH=x86_64
GPU_ARCH=gfx906
LLVM_VERSION=17
OFFLINE=1
JOBS=32

# 0: Nothing; 1: Build and install; 2: Configure, build and install; 3: Clean, configure, build and install.
BUILD_CHROMA=0
BUILD_CHROMA_JIT=0
BUILD_MILC=0
BUILD_PYQUDA=2

ROOT=$(cd $(dirname ${BASH_SOURCE[0]:-${(%):-%x}}) && pwd)
SRC=${ROOT}
BIN=${ROOT}/build
DST=${ROOT}/install

source ${SRC}/build_common.sh

export AMDGPU_TARGETS=${GPU_ARCH}

build ${BUILD_QMP} qmp qmp \
    -DQMP_MPI=ON

build ${BUILD_QDPXX} qdpxx qdpxx \
    -DQMP_DIR=${DST}/qmp/lib/cmake/QMP

build_quda ${BUILD_QUDA} quda-${GPU_ARCH} quda \
    -DQUDA_TARGET_TYPE=HIP -DQUDA_MAX_KERNEL_ARG_SIZE=0 \
    -DQUDA_QMP=ON -DQUDA_QIO=ON \
    -DQMP_DIR=${DST}/qmp/lib/cmake/QMP -DQIO_DIR=${DST}/qdpxx/lib/cmake/QIO

# ... 其余 chroma / qdp-jit / quda-jit 分支均为 0，不执行 ...

build_quda ${BUILD_QUDA_MPI} quda-mpi-${GPU_ARCH} quda \
    -DQUDA_TARGET_TYPE=HIP -DQUDA_MAX_KERNEL_ARG_SIZE=0 \
    -DQUDA_MPI=ON
    # -DQUDA_MULTIGRID_NVEC_LIST="6,24,32,64,96" \
```

`build_common.sh` 中与 QUDA 相关的核心部分（完整函数见原文件）：
```bash
function mkdir_cp_sha256() {
    # mkdir_cp_sha256 FILE DIR SHA256
    if ! { [ -f $2/$1 ] && [ "$(sha256sum $2/$1 | awk '{print $1}')" == "$3" ]; }; then
        mkdir -p $2
        cp ${SRC}/$1 $2
    fi
}

function build_quda() {
    # build_quda LEVEL DIR SRC [CMAKE_OPTIONS...]
    if [ $1 -gt 0 ]; then
        mkdir -p ${BIN}/$2
        cd ${BIN}/$2
        if [ $1 -gt 1 ]; then
            rm -rf CMakeCache.txt
            if [ $1 -gt 2 ]; then rm -rf ./*; fi
            if [ ${OFFLINE} -gt 0 ]; then
                mkdir_cp_sha256 CPM_0.40.2.cmake cmake \
                    c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d
                mkdir_cp_sha256 e67c494cba7180066e73b9f6234d0b2129f1cdf5.tar.bz2 \
                    _deps/eigen-subbuild/eigen-populate-prefix/src \
                    98d244932291506b75c4ae7459af29b1112ea3d2f04660686a925d9ef6634583
            fi
            cmake -DCMAKE_INSTALL_PREFIX=${DST}/$2 ${SRC}/$3 \
                -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=RELEASE \
                -DQUDA_BUILD_SHAREDLIB=${SHARED_LIBS} \
                -DQUDA_GPU_ARCH=${GPU_ARCH} -DQUDA_DIRAC_DEFAULT_OFF=ON \
                -DQUDA_DIRAC_WILSON=${QUDA_CLOVER_WILSON} \
                -DQUDA_DIRAC_CLOVER=${QUDA_CLOVER_WILSON} \
                -DQUDA_DIRAC_DOMAIN_WALL=${QUDA_DOMAIN_WALL} \
                -DQUDA_DIRAC_STAGGERED=${QUDA_STAGGERED} \
                -DQUDA_DIRAC_TWISTED_MASS=${QUDA_TWISTED_CLOVER} \
                -DQUDA_DIRAC_TWISTED_CLOVER=${QUDA_TWISTED_CLOVER} \
                -DQUDA_DIRAC_LAPLACE=${QUDA_LAPLACE} \
                -DQUDA_DIRAC_COVDEV=${QUDA_COVDEV} \
                -DQUDA_CLOVER_DYNAMIC=${QUDA_CLOVER_DYNAMIC} \
                -DQUDA_CLOVER_RECONSTRUCT=${QUDA_CLOVER_DYNAMIC} \
                -DQUDA_MULTIGRID=${QUDA_MULTIGRID} \
                ${@:4} && cmake --build . -j${JOBS} && cmake --install .
        fi
    fi
}

# BUILD_PYQUDA 块（本树 BUILD_PYQUDA=2）：
if [ ${BUILD_PYQUDA} -gt 0 ]; then
    BUILD_QUDA_MPI=2
    SHARED_LIBS=ON
    QUDA_CLOVER_WILSON=ON
    QUDA_STAGGERED=ON
    QUDA_CLOVER_DYNAMIC=OFF
    QUDA_MULTIGRID=ON
fi
# 默认：QUDA_DIRAC_LAPLACE=ON, QUDA_COVDEV=ON, QUDA_DOMAIN_WALL=OFF,
# QUDA_TWISTED_CLOVER=OFF, 其余 Dirac 默认关闭（-DQUDA_DIRAC_DEFAULT_OFF=ON）。
```

`sub.sh`（原构建作业模板，jiangxy_1 的账号；**不要按此原样超出本项目
资源上限**）：
```bash
#!/bin/bash
#SBATCH --partition kshdnormal
#SBATCH --exclusive
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 4
#SBATCH --cpus-per-task 7
#SBATCH --gres dcu:4
#SBATCH --mem 100G
#SBATCH --output build.log
echo $(nproc)
./build.sh
```
本树 `BUILD_PYQUDA=2` 只实际构建/安装了 **`quda-mpi-gfx906`**
（`QUDA_MPI=ON`，`QUDA_QMP=OFF`，`QUDA_QIO=OFF`），没有构建
`qmp`/`qdpxx`/`chroma`/`qdp-jit`/`quda-jit`。

## 3. 生效配置（`build/quda-mpi-gfx906/CMakeCache.txt` + `build.log`）

| 类别 | 变量 / 值 | 说明 |
|---|---|---|
| 目标 | `QUDA_TARGET_TYPE=HIP`、`QUDA_GPU_ARCH=gfx906`、`AMDGPU_TARGETS=gfx906`（`build.sh` 导出；当前重配 cache 是 26.04 多 arch，见 §1 陷阱） | DCU/HIP |
| 工具链 | DTK 25.04.4 `dcc`/`clang++`（Clang 17.0.0）、MPI hpcx 2.11.0/gcc-7.3.1、CMake 3.23.3 | 以 `build.log`/RUNPATH 为准 |
| 构建类型 | `CMAKE_BUILD_TYPE=RELEASE`、`CMAKE_HIP_FLAGS_RELEASE=-O3 -w`、`CMAKE_CXX_FLAGS=-Wno-return-type -Wno-inconsistent-missing-override` | 原树 |
| 共享库 | `QUDA_BUILD_SHAREDLIB=ON`、`CMAKE_INSTALL_PREFIX=.../install/quda-mpi-gfx906` | |
| 精度 | `QUDA_PRECISION=14` → `QUDA_DSLASH_PREC_LIST=HALF;SINGLE;DOUBLE`；`QUDA_ORDER_DOUBLE=2, SINGLE=4, HALF=8, QUARTER=8` | 三精度（double/single/half） |
| Dirac | `QUDA_DIRAC_DEFAULT_OFF=ON`；`QUDA_DIRAC_WILSON=ON`、`CLOVER=ON`、`STAGGERED=ON`、`LAPLACE=ON`、`COVDEV=ON`；`DOMAIN_WALL=OFF`、`TWISTED_MASS/CLOVER=OFF` | `dslash_wilson_clover`、`dslash_wilson_clover_preconditioned`、`dslash_wilson`、`dslash_staggered`、`dslash_improved_staggered`、`laplace` |
| Clover | `QUDA_CLOVER_DYNAMIC=OFF`、`QUDA_CLOVER_RECONSTRUCT=OFF`、`QUDA_RECONSTRUCT=7`、`QUDA_CLOVER_CHOLESKY_PROMOTE=ON` | 无动态/压缩 Clover |
| MG | `QUDA_MULTIGRID=ON`、`QUDA_MULTIGRID_NVEC_LIST=6,24,32`、`QUDA_MULTIGRID_MRHS_LIST=16`、`QUDA_MAX_MULTI_RHS=16`、`QUDA_MAX_MULTI_BLAS_N=4` | `build.sh` 里 `64,96` 只是注释，未启用 |
| 接口 | `QUDA_MPI=ON`、`QUDA_QMP=OFF`、`QUDA_QIO=OFF`、`QUDA_QDPJIT=OFF`、`QUDA_INTERFACE_MILC=ON`、`QUDA_INTERFACE_QDP=ON`、`QUDA_INTERFACE_ALL=OFF` | PyQUDA 走 MPI 自有 I/O，QIO 未编入（`strings` 有 `QIO support has not been enabled`） |
| HIP/DCU | `QUDA_MAX_KERNEL_ARG_SIZE=0` | 关闭 4096 B kernel 参数静态上限（DCU/HIP 关键设置；默认 4096） |
| Eigen | `QUDA_USE_EIGEN=ON`、`QUDA_DOWNLOAD_EIGEN=ON`、`QUDA_EIGEN_VERSION=3.4.0`；离线 `CPM_0.40.2.cmake` 与 `e67c494c...tar.bz2` 按 sha256 预放 | 离线构建 |
| 其他 | `QUDA_BUILD_NATIVE_FFT=ON`、`QUDA_BUILD_NATIVE_LAPACK=ON`、`QUDA_BLAS_PREFETCH_TYPE=THREAD`、`QUDA_BUILD_ALL_TESTS=ON`、`QUDA_INSTALL_ALL_TESTS=ON`、`QUDA_CTEST_DISABLE_BENCHMARKS=ON` | 测试二进制已安装 |

`build.log` 的配置阶段关键行：
```
-- QUDA 1.1.0 (d615172-dirty) **
-- QUDA target: HIP
-- QUDA_DSLASH_FILENAME_LIST=dslash_wilson_clover;dslash_wilson_clover_preconditioned;dslash_wilson;dslash_staggered;dslash_improved_staggered;laplace
-- QUDA_DSLASH_PREC_LIST=HALF;SINGLE;DOUBLE
-- QUDA_MULTIGRID_NVEC_LIST=6,24,32
-- QUDA_MULTIGRID_MRHS_LIST=16
-- Looking for a HIP compiler - /public/software/compiler/rocm/dtk-25.04.4/llvm/bin/dcc
-- Building for GPU Architectures: gfx906
-- Max number of rhs per kernel: 16
```

## 4. 源码补丁（`quda/` 的 3 个未提交修改）

`git -C .../quda diff`：

```diff
diff --git a/cmake/find_target_cuda_dependencies.cmake b/cmake/find_target_cuda_dependencies.cmake
@@ -1,6 +1,5 @@
 # CUDA Specific CMake
-
-enable_language(CUDA)
 
 find_dependency(CUDAToolkit REQUIRED)

diff --git a/cmake/find_target_hip_dependencies.cmake b/cmake/find_target_hip_dependencies.cmake
@@ -1,5 +1,4 @@
 # HIP Specific CMake
-enable_language(HIP)
 
 if (NOT DEFINED ROCM_PATH )
   if (NOT DEFINED ENV{ROCM_PATH} )

diff --git a/lib/targets/hip/quda_api.cpp b/lib/targets/hip/quda_api.cpp
@@ -126,9 +126,16 @@ namespace quda
   qudaError_t qudaLaunchKernel(const kernel_t &kernel, const TuneParam &tp, const qudaStream_t &stream, const void *arg)
   {
     auto func = kernel.func;
-    void *args[] = {const_cast<void *>(arg)};
-    PROFILE(hipError_t error = hipLaunchKernel(func, tp.grid, tp.block, args, tp.shared_bytes, get_stream(stream)),
-            QUDA_PROFILE_LAUNCH_KERNEL);
+    struct hipFuncAttributes attr;
+    qudaFuncGetAttributes(attr, func);
+    hipError_t error;
+    if (tp.block.x * tp.block.y * tp.block.z > attr.maxThreadsPerBlock) {
+      error = hipErrorLaunchFailure;
+    } else {
+      void *args[] = {const_cast<void *>(arg)};
+      PROFILE(error = hipLaunchKernel(func, tp.grid, tp.block, args, tp.shared_bytes, get_stream(stream)),
+              QUDA_PROFILE_LAUNCH_KERNEL);
+    }
     set_runtime_error(error, __func__, kernel.name.c_str(), __FILE__, __STRINGIFY__(__LINE__), activeTuning());
     return error == hipSuccess ? QUDA_SUCCESS : QUDA_ERROR;
   }
```

含义：
1. 去掉 `enable_language(CUDA)` / `enable_language(HIP)`：避免 DTK 的
   `dcc`/HIP 语言探测在 CMake 阶段重复/冲突（CXX 编译器已经由
   `CMAKE_CXX_COMPILER=clang++` 指定）。
2. `qudaLaunchKernel` 在 launch 前查询 `hipFuncAttributes`，当 block
   线程数超过 `maxThreadsPerBlock` 时返回 `hipErrorLaunchFailure`，避免
   DCU 上无效 block 触发运行时错误/崩溃。

## 5. "满血"边界：double MG 未启用（共享库是混合精度 c128 MG）

`quda/include/multigrid.h` 顶部是上游原样：
```cpp
// at the moment double-precision multigrid is only enabled when debugging
#ifdef HOST_DEBUG
//#define GPU_MULTIGRID_DOUBLE
#endif
```
因此当前 `libquda.so` 的 `strings` 含：
```
Multigrid not supported in double precision
Double precision multigrid has not been enabled
```
即本共享库的 c128 MG **只能走 QUDA 的混合精度路径**（double 外层 +
single MG 内核，PyQUDA/QUDA benchmark 的 `cuda_prec_sloppy=SINGLE`）；
c128 BiCGStab 仍是均匀 double。`QUDA_PRECISION=14` 含 DOUBLE 精度但
并不等于 double MG 模板被实例化。

**若要真正的 double MG（"满血" double 路径）**，在独立可写副本中：
1. 修改 `include/multigrid.h`：把
   `#define GPU_MULTIGRID_DOUBLE` 移出 `#ifdef HOST_DEBUG`（或直接在
   文件顶部加 `#define GPU_MULTIGRID_DOUBLE`）。
2. 配置时关闭会造成模板编译冲突的双精度粗算符路径：
   `-DQUDA_DIRAC_STAGGERED=OFF -DQUDA_DIRAC_DOMAIN_WALL=OFF`
   （历史记录：日志 `logs/v202612072035.txt` 记录第一次启用
   `GPU_MULTIGRID_DOUBLE` 后 staggered coarse-op 模板编译失败，关闭
   `QUDA_DIRAC_STAGGERED`/`QUDA_DIRAC_DOMAIN_WALL` 后重建，作业
   `75226102`；代价是失去 staggered/domain-wall Dirac）。
3. 其余选项沿用 §2/§3（DTK 25.04.4、gfx906、HIP、`QUDA_MAX_KERNEL_ARG_SIZE=0`、
   `QUDA_MULTIGRID_NVEC_LIST=6,24,32`、`QUDA_PRECISION=14`）。
4. 构建后验证：
   `strings libquda.so | grep "Double precision multigrid has not been enabled"`
   应无输出；`strings libquda.so | grep gfx906` 与版本串正确；
   用 `python`/`pyquda` 的 c128 MG 契约确认 `cuda_prec_sloppy` 可按需设
   DOUBLE（需同时检查 PyQUDA 是否允许 double MG；当前 benchmark 的
   契约默认 c128 MG 强制 single sloppy）。

**不要**把"`QUDA_PRECISION=14`"误当作 double MG 已启用；以
`strings`/`multigrid.h` 为准。

## 6. 可复现重建步骤（独立目录，不写共享树）

```bash
# 1) 复制源码到可写目录（例如 data/tmp/quda-dcu-rebuild）
cp -a /public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/quda \
      /home/sunpeng_1/PyQCU/data/tmp/quda-dcu-rebuild
# 2) 加载本机 DTK 25.04.4 与 MPI 模块（见 skills/pyqcu-env-kunshan/SKILL.md 硬约束 4）
# 3) 离线 Eigen/CPM 文件（sha256 必须匹配）
cp /public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/CPM_0.40.2.cmake \
   /public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/e67c494cba7180066e73b9f6234d0b2129f1cdf5.tar.bz2 \
   <build-root>/
# 4) 配置（干净目录；GPU_ARCH 必须 gfx906；DTK 必须 25.04.4）
export AMDGPU_TARGETS=gfx906
cmake -S <rebuild>/quda -B <build-dir> \
  -DCMAKE_INSTALL_PREFIX=<install-dir> \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=RELEASE \
  -DQUDA_BUILD_SHAREDLIB=ON -DQUDA_TARGET_TYPE=HIP -DQUDA_GPU_ARCH=gfx906 \
  -DQUDA_MAX_KERNEL_ARG_SIZE=0 -DQUDA_MPI=ON \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON \
  -DQUDA_DIRAC_STAGGERED=ON -DQUDA_DIRAC_DOMAIN_WALL=OFF \
  -DQUDA_DIRAC_TWISTED_MASS=OFF -DQUDA_DIRAC_TWISTED_CLOVER=OFF \
  -DQUDA_DIRAC_LAPLACE=ON -DQUDA_DIRAC_COVDEV=ON \
  -DQUDA_CLOVER_DYNAMIC=OFF -DQUDA_CLOVER_RECONSTRUCT=OFF \
  -DQUDA_MULTIGRID=ON -DQUDA_MULTIGRID_NVEC_LIST=6,24,32 \
  -DQUDA_MULTIGRID_MRHS_LIST=16 \
  -DQUDA_USE_EIGEN=ON -DQUDA_DOWNLOAD_EIGEN=ON
cmake --build <build-dir> -j8 && cmake --install <build-dir>
```
> 在共享计算节点上构建时，按项目资源上限提交（≤8 tasks、≤4 CPU/task、
> ≤2h；不要照搬 `sub.sh` 的 `--exclusive`/4×7 CPU/32 jobs）。完整重建
> 耗时远超 2h，按需分批/增时或由管理员在构建队列完成。

## 7. 验证与在基准中的用法

```bash
# 库身份
sha256sum /public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906/lib/libquda.so
readelf -d .../libquda.so | grep -E "RUNPATH|NEEDED"
strings .../libquda.so | grep -E "1\.1\.0|Double precision multigrid|QIO support"

# 基准环境变量（PyQUDA venv）
export QUDA_PATH=/public/home/jiangxy_1/Build-USQCD-SciDAC/scidac/install/quda-mpi-gfx906
export QUDA_ENABLE_TUNING=0
export PYQCU_QUDA_ARRAY_BACKEND=cupy
# PyQUDA 0.10.51 以 QUDA_PATH 加载该 libquda.so；c64 用单精度、
# c128 BiCGStab 用均匀 double、c128 MG 走 double 外层 + single MG
# （QUDA_MULTIGRID_NVEC_LIST=6,24,32；nvec=24 在 1-rank 16 GiB 上 OOM）。
```

## 8. 常见坑

- **DTK 版本**：运行期 binding 必须与 RUNPATH 的 DTK 25.04.4 匹配；
  当前 `CMakeCache.txt` 的 DTK 26.04 是后续重配，不代表已安装库。
- **GPU arch**：`AMDGPU_TARGETS=gfx906`；若 cache 已有多 arch，清理后
  重配或显式 `-DQUDA_GPU_ARCH=gfx906`。
- **`QUDA_MAX_KERNEL_ARG_SIZE=0`** 不能丢；默认 4096 在 HIP/DCU 上
  会限制内核参数。
- **QIO/QMP**：`quda-mpi-gfx906` 未编 QIO/QMP；PyQUDA 走 MPI 自有
  I/O，不要指望 QUDA 的 QIO；如需 QIO 需另建 `quda-${GPU_ARCH}` 目标。
- **double MG**：共享库没有；见 §5，不要只看 `QUDA_PRECISION=14`。
- **只读共享树**：不要 `cmake`/`make` 写回 `jiangxy_1` 的 build/install；
  复制到自己的 `data/**`。
