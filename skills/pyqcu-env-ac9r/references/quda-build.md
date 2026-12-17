# QUDA 在 AC9R 的源码构建（HIP / gfx906）

> **⚠ 2026-12-17 晚第三次严重错误提醒（与 QUDA 构建无关但属 AC9R 测量警示）**：
> v2 aligned qcu_mg in-run 行因 CUDA null-builder `clover_odd_inv=clover_even_inv`
> 别名 bug 作废（FGMRES-GATE 关闭，mu10 1934 it/9.34 s vs 显式 cache
> 51 it/1.943 s）；QUDA lib/hash/tuning 数据未受影响。修复与 v3 重测见
> `logs/v202612172050.txt`；发布 MG 数据前必须 gate_events=0 + 显式 cache A/B。

本文件是 **从零重建 `libquda.so`** 的权威步骤，也是排错手册。所有命令都在 2026-12-01
实际执行过；每次失败都有原始报错。

## 1. 为什么必须自己构建

`/public/software/apps/quda` 是 **2020-11-20** 的产物，两处硬伤：

```bash
$ ldd /public/software/apps/quda/lib/libquda.so | grep "not found"
        libhip_hcc.so.3 => not found
$ grep -c QudaFFTSymmType /public/software/apps/quda/include/enum_quda.h
0
```

1. `libhip_hcc.so.3` 是 DTK 1.x/2.x 的 HIP 运行时，DTK 24.04.3 起已换成
   `libamdhip64.so`，该库**任何现存 DTK 版本都不再提供**。
2. 它的 `quda.h` 没有 `QudaFFTSymmType`，而 PyQUDA 0.10.54 的
   `pyquda/src/quda.pxd:1144` 必须用到该类型 → Cython 编译直接失败：
   `'QudaFFTSymmType' is not a type identifier`。

PyQUDA 最老的发布版（0.9.1，2024-11-04）同样需要该类型，**没有可回退的旧版**。
因此只能用 `~/quda` 源码重建（该源码 `git describe` =
`devel-pre-merge-1-25-22-4942-gaf7e15080`，含该枚举）。

## 2. 计算节点无外网：必须预取依赖

QUDA 的 CMake 会经 CPM 下载两样东西，计算节点执行时全部超时失败。

### 2.1 CPM 本体

`~/quda/cmake/CPM.cmake` 只有 961 B，是个下载引导脚本：

```cmake
set(CPM_DOWNLOAD_VERSION 0.40.2)
set(CPM_HASH_SUM "c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d")
file(DOWNLOAD https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake
     ${CPM_DOWNLOAD_LOCATION} EXPECTED_HASH SHA256=${CPM_HASH_SUM})
include(${CPM_DOWNLOAD_LOCATION})
```

离线时 `file(DOWNLOAD)` 留下零字节文件，`include()` 静默失败，表现为：

```text
CMake Error at CMakeLists.txt:456 (CPMAddPackage):
  Unknown CMake command "CPMAddPackage".
```

预取（登录节点）：

```bash
mkdir -p ~/quda-build/cpm-cache/cpm
curl -fsSL -o ~/quda-build/cpm-cache/cpm/CPM_0.40.2.cmake \
  https://github.com/cpm-cmake/CPM.cmake/releases/download/v0.40.2/CPM.cmake
sha256sum ~/quda-build/cpm-cache/cpm/CPM_0.40.2.cmake
# 必须等于 c8cdc32c03816538ce22781ed72964dc864b2a34a310d3b7104812a5ca2d835d
```

### 2.2 Eigen

`CMakeLists.txt` 里 `CPMAddPackage(NAME Eigen URL https://gitlab.com/libeigen/eigen/-/archive/e67c494...tar.bz2
URL_HASH SHA256=98d244932291506b75c4ae7459af29b1112ea3d2f04660686a925d9ef6634583)`。

**关键**：CPM 的源码缓存布局是按哈希命名的，必须放到它期望的路径，否则仍会联网：

```bash
cd ~/quda-build/cpm-cache
curl -fsSL -o eigen.tar.bz2 \
  "https://gitlab.com/libeigen/eigen/-/archive/e67c494cba7180066e73b9f6234d0b2129f1cdf5.tar.bz2"
sha256sum eigen.tar.bz2   # 98d244932291506b75c4ae7459af29b1112ea3d2f04660686a925d9ef6634583
mkdir -p eigen/620d2e3b4584fdc1b90f087cffd8ed1754284f49
tar -xjf eigen.tar.bz2 -C eigen/620d2e3b4584fdc1b90f087cffd8ed1754284f49 --strip-components=1
```

目录名 `620d2e3b4584fdc1b90f087cffd8ed1754284f49` 是 CPM 由 `URL` 算出的哈希；
放错会重新联网。成功日志是 `-- CPM: Adding package Eigen@3.4.0 (3.4.0 at ...)`，
注意是 **`at`**（用本地）而不是 **`to`**（要下载）。

然后 CMake 传 `-DCPM_SOURCE_CACHE=$HOME/quda-build/cpm-cache`。

## 3. amd_comgr 必须用环境变量

`enable_language(HIP)` 内部会 `find_package(amd_comgr)`（由
`$DTKROOT/lib/cmake/hip-lang/hip-lang-config.cmake:88` 触发）。该包在
`$DTKROOT/lib64/cmake/amd_comgr`，不在默认搜索路径。

用 `-Damd_comgr_DIR=...` 传**不管用**：`CMAKE_DETERMINE_COMPILER_ABI` 走的是
`try_compile` 子项目，`-D` 缓存变量不会自动传进子项目，仍报：

```text
Could not find a package configuration file provided by "amd_comgr" with any of the
following names: amd_comgr.cps / amd_comgrConfig.cmake / amd_comgr-config.cmake
```

必须用**环境变量**：

```bash
export CMAKE_PREFIX_PATH="$DTKROOT/lib64/cmake:$DTKROOT/lib/cmake:$CONDA_PREFIX"
export amd_comgr_DIR="$DTKROOT/lib64/cmake/amd_comgr"
```

验证方式（登录节点即可）：

```bash
mkdir -p /tmp/_cmtest && cd /tmp/_cmtest
printf 'cmake_minimum_required(VERSION 3.20)\nproject(t CXX)\nfind_package(amd_comgr)\nmessage(STATUS "found: ${amd_comgr_FOUND}")\n' > CMakeLists.txt
CMAKE_PREFIX_PATH="$DTKROOT/lib64/cmake" cmake .
```

## 4. 主机编译器必须是 DTK 的 clang

默认 CMake 会选 conda 的 `c++`（GCC 16.2.0），它不认识 HIP 的 `--offload-arch`：

```text
c++: error: unrecognized command-line option '--offload-arch=gfx906'
```

显式指定：

```bash
-DCMAKE_C_COMPILER="$DTKROOT/llvm/bin/clang" \
-DCMAKE_CXX_COMPILER="$DTKROOT/llvm/bin/clang++" \
-DCMAKE_HIP_COMPILER="$DTKROOT/llvm/bin/clang++"
```

成功时配置日志有三行同一版本：

```text
-- The CXX compiler identification is Clang 17.0.0
-- The C compiler identification is Clang 17.0.0
-- The HIP compiler identification is Clang 17.0.0
```

MPI 仍用 conda 那套（必须与 `mpi4py` 一致，见 `pyquda-install.md` §1）：

```bash
-DQUDA_MPI=ON \
-DMPI_C_COMPILER="$CONDA_PREFIX/bin/mpicc" \
-DMPI_CXX_COMPILER="$CONDA_PREFIX/bin/mpicxx"
```

## 5. C++20 标准库头：三选一，只有 GCC 13 可用

QUDA 声明 `set(CMAKE_CXX_STANDARD 20)`，源码 `include/array.h:3` 直接
`#include <concepts>`。三种可选头都不行或只有一种行：

| 来源 | 结果 |
|---|---|
| clang 默认（devtoolset-7 的 GCC 7） | `fatal error: 'concepts' file not found` |
| conda base 的 GCC 16.2.0 | 头部语法太新，clang 15 报 `compare:577: overloaded 'operator()' cannot be a static member function`；clang 17 也崩 |
| **独立前缀 GCC 13.4.0** | ✅ 已验证 clang 15 与 17 都能编译 `<concepts>` / `<compare>` / `<ranges>` |

创建：

```bash
mamba create -y -p ~/quda-build/gcc13 gxx_linux-64=13
```

得到头目录 `~/quda-build/gcc13/lib/gcc/x86_64-conda-linux-gnu/13.4.0/include/c++`
（注意 `concepts` 就在这一层，**不在** 版本号子目录里）。

**必须同时设 `CMAKE_CXX_FLAGS` 与 `CMAKE_HIP_FLAGS`**：`.cpp` 走 CXX 通道，
`.cu` 走 HIP 通道，只设前者时 `.cu` 仍报 `'concepts' file not found`。

## 6. device 端 placement new 补丁

QUDA 的 `include/kernels/reduce_init.cuh:20` 在 `__device__` 函数里用 placement new：

```cpp
__device__ void operator()(int i) { new (arg.count + i) typename Arg::T {0}; }
```

libstdc++ 的 `<new>` 只声明 host 版 `operator new(size_t, void*)`，clang 的 HIP 前端报：

```text
error: no matching 'operator new' function for non-allocating placement new expression; include <new>
```

`-include new` **不管用**（`<new>` 里的那个重载被标记为 host-only）；只加
`__device__ operator new` 也不够，还会报：

```text
error: reference to __host__ function 'operator delete' in __global__ function
```

必须**成对**提供。已写成头文件 `~/quda-build/include-stub/quda_device_new.h`：

```cpp
#pragma once
#include <cstddef>
#include <new>
#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
__device__ void *operator new(std::size_t, void *ptr) noexcept { return ptr; }
__device__ void operator delete(void *, void *) noexcept {}
#endif
```

通过 `-include` 强制前置包含。注意**不要**用 `__forceinline__`——host 编译遍不认识它
（`error: unknown type name '__forceinline__'`）。

同一类"缺 `<new>`"的文件不止一个（实测 `dslash_shmem_helper.cuh`、`object.h`、
`externals/json.hpp`、`reduce_helper.cu`、`eig_trlm_3d.cpp` 等），`-include` 一次覆盖。

## 7. 链接期缺 clang 运行时库

编译到 86% 后链接失败：

```text
/opt/rh/devtoolset-7/root/usr/lib/gcc/x86_64-redhat-linux/7/../../../../bin/ld:
  cannot find -lclang_rt.builtins-x86_64
clang++: error: linker command failed with exit code 1
```

原因：链接由 devtoolset-7 的 `ld` 执行，搜索路径里没有 clang 的 builtins 静态库。
它实际在 `$DTKROOT/dcc/lib/clang/17.0.0/lib/linux/libclang_rt.builtins-x86_64.a`。

```bash
CLANG_RT_LIB_DIR="$DTKROOT/dcc/lib/clang/17.0.0/lib/linux"
-DCMAKE_EXE_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR"
-DCMAKE_SHARED_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR"
-DCMAKE_MODULE_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR"
```

`libquda.so` 还缺 `libomp.so`，它在 `$DTKROOT/dcc/lib/libomp.so`，运行时补进
`LD_LIBRARY_PATH` 即可。

## 8. 跳过 tests：只构建 `quda` 目标

全量 `cmake --build` 会连带编译 `tests/`（`dslash_ctest` 等），它们因测试程序自身的
libstdc++ 链接不一致而失败：

```text
undefined reference to `std::__cxx11::basic_stringstream<char,...>::basic_stringstream()'
```

这与核心库无关。只构建并安装库：

```bash
cmake --build "$BUILD_DIR" --target quda -j8
cmake --install "$BUILD_DIR"
```

`cmake --install` 仍会因 `tests/dslash_test` 不存在而报一条 `file INSTALL cannot find
...`，但 `lib/libquda.so` 与 `include/quda.h` 已经装好，可忽略。

## 9. 完整 CMake 配置（可直接套用）

```bash
export CPM_SOURCE_CACHE="$HOME/quda-build/cpm-cache"
export CMAKE_PREFIX_PATH="$DTKROOT/lib64/cmake:$DTKROOT/lib/cmake:$CONDA_PREFIX"
export amd_comgr_DIR="$DTKROOT/lib64/cmake/amd_comgr"

CONDA_CXX_INC="$HOME/quda-build/gcc13/lib/gcc/x86_64-conda-linux-gnu/13.4.0/include/c++"
CXX_INC_FLAGS="-I$CONDA_CXX_INC -I$CONDA_CXX_INC/x86_64-conda-linux-gnu \
               -include $HOME/quda-build/include-stub/quda_device_new.h"
CLANG_RT_LIB_DIR="$DTKROOT/dcc/lib/clang/17.0.0/lib/linux"

cmake -S "$HOME/quda" -B "$HOME/quda-build/quda-build" \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DCMAKE_INSTALL_PREFIX="$HOME/quda-build/quda-install" \
    -DCPM_SOURCE_CACHE="$CPM_SOURCE_CACHE" \
    -DCMAKE_C_COMPILER="$DTKROOT/llvm/bin/clang" \
    -DCMAKE_CXX_COMPILER="$DTKROOT/llvm/bin/clang++" \
    -DCMAKE_HIP_COMPILER="$DTKROOT/llvm/bin/clang++" \
    -DCMAKE_CXX_FLAGS="$CXX_INC_FLAGS -Wno-unknown-warning-option" \
    -DCMAKE_HIP_FLAGS="$CXX_INC_FLAGS -Wno-unknown-warning-option" \
    -DCMAKE_EXE_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR" \
    -DCMAKE_SHARED_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR" \
    -DCMAKE_MODULE_LINKER_FLAGS="-L$CLANG_RT_LIB_DIR" \
    -DQUDA_TARGET_TYPE=HIP \
    -DQUDA_GPU_ARCH=gfx906 \
    -DQUDA_MPI=ON \
    -DMPI_C_COMPILER="$CONDA_PREFIX/bin/mpicc" \
    -DMPI_CXX_COMPILER="$CONDA_PREFIX/bin/mpicxx" \
    -DQUDA_BUILD_SHAREDLIBS=ON \
    -DQUDA_DIRAC_DOMAIN_WALL=ON \
    -DQUDA_CLOVER_DYNAMIC=OFF \
    -DQUDA_CLOVER_RECONSTRUCT=OFF \
    -DQUDA_DIRAC_NDEG_TWISTED_CLOVER=OFF \
    -DQUDA_DIRAC_NDEG_TWISTED_MASS=OFF \
    -DQUDA_DIRAC_TWISTED_CLOVER=OFF \
    -DQUDA_DIRAC_TWISTED_MASS=OFF \
    -DQUDA_INTERFACE_MILC=OFF \
    -DQUDA_LAPLACE=ON \
    -DQUDA_MULTIGRID=ON
```

`QUDA_GPU_ARCH` 必须在计算节点探测（登录节点无设备，`rocm_agent_enumerator` 只输出
`gfx000`）。过滤占位项：

```bash
GPU_ARCH="$(rocm_agent_enumerator 2>/dev/null | grep -oE '^gfx[0-9]+' | grep -v '^gfx000$' | head -1)"
```

兜底可用模块声明的 `AMDGPU_TARGETS`（`gfx906;gfx926;gfx928`，取第一项）。
**用 `gfx000` 编出来的库在真卡上跑不起来**。

## 10. 构建耗时与看门狗

实测（8 核、`-j8`）：配置约 40 s，编译到 86% 约 **62 min**，全部约 75 min。

因此 `build-quda.sh` 的看门狗设为：**10 min 健康检查**、**90 min 硬终止**，`--time=02:00:00`。
健康检查打印进程状态、内存、`.o` 计数与 `rocm-smi --showuse`。

## 11. 失败模式速查

| 现象 | 根因 | 修法 |
|---|---|---|
| `Unknown CMake command CPMAddPackage` | 计算节点无外网，CPM 本体没下到 | 预取到 `cpm-cache/cpm/CPM_0.40.2.cmake` |
| `-- CPM: Adding package Eigen@3.4.0 (3.4.0 to ...)` | 缓存布局不对，仍在下载 | 放到 `eigen/620d2e3b.../`，日志应变 `at` |
| `Could not find ... amd_comgr` | `try_compile` 子项目不继承 `-D` | 用环境变量 `CMAKE_PREFIX_PATH` |
| `unrecognized command-line option '--offload-arch'` | 主机编译器是 GCC | 指定 DTK clang |
| `'concepts' file not found` | 标准库太旧或 flags 没覆盖 HIP 通道 | GCC 13 头 + 同时设 `CMAKE_HIP_FLAGS` |
| `overloaded 'operator()' cannot be a static member` | 用了 GCC 16 的头 | 换 GCC 13 |
| `clang-15 ... Segmentation fault` | DTK 24.04.3 的 clang 15 在 `Sema::InstantiateFunctionDefinition` 崩溃 | 换 DTK 25.04.2（clang 17） |
| `no matching 'operator new' ... include <new>` | device 端缺 placement new | `-include quda_device_new.h` |
| `cannot find -lclang_rt.builtins-x86_64` | 链接器缺 clang 运行时路径 | 三个 `*_LINKER_FLAGS` 加 `-L` |
| 编译 86% 后 tests 链接失败 | 测试程序自身 libstdc++ 不一致 | `--target quda` 跳过 |

## 12. 验收

```bash
test -f "$QUDA_PATH/lib/libquda.so" && ls -lh "$QUDA_PATH/lib/libquda.so"
ldd "$QUDA_PATH/lib/libquda.so" | grep "not found" || echo DEPS-OK
strings -a "$QUDA_PATH/lib/libquda.so" | grep -oE 'gfx[0-9]+' | sort -u   # gfx906
grep -c QudaFFTSymmType "$QUDA_PATH/include/enum_quda.h"                  # 2
```

期望指纹见 `environment-facts.md` §5.1。

## 13. 满血（full build）QUDA 独立构建（2026-12-16，AC9R；历史对照为 tune-off，tuned 需 --quda-tuning/QUDA_ENABLE_TUNING=1）

对齐 `pyqcu-env-kunshan` 的满血配置，单独建源码/构建/安装前缀，**不覆盖**
原有 `~/quda-build/quda-install`（默认 `env.sh` 仍指向旧前缀）：

| 路径 | 用途 |
|---|---|
| `~/quda-build/quda-src-full` | QUDA `af7e15080` + 3 个 Kunshan HIP 补丁 |
| `~/quda-build/build-quda-full.sh` | 配置+构建+安装脚本（`QUDA_BUILD_JOBS` 默认 2） |
| `~/quda-build/quda-build-full` | 构建目录（344 个 `.cu.o`，约 780 MB） |
| `~/quda-build/quda-install-full` | 安装前缀（`lib/libquda.so` + 133 头 + cmake 配置） |
| `~/quda-build/pyquda-full-site` | 链接满血库重建的 PyQUDA 扩展（0.10.54） |
| `~/quda-build/build-pyquda-ext-full.sh` | 扩展构建脚本 |

- 关键配置：HIP `gfx906`、DTK 25.04.2、`QUDA_MAX_KERNEL_ARG_SIZE=0`、
  `QUDA_PRECISION=14`、`QUDA_RECONSTRUCT=7`、Wilson/Clover/Staggered/
  Laplace/Covdev ON、DomainWall/Twisted* OFF、
  `QUDA_MULTIGRID_NVEC_LIST=6,24,32`、`QUDA_MULTIGRID_MRHS_LIST=16`、
  `QUDA_MAX_MULTI_RHS=16`、`QUDA_MAX_MULTI_BLAS_N=4`、MILC+QDP ON、
  QIO/QMP/QDPJIT OFF、Eigen 3.4.0、native FFT/LAPACK ON、
  `QUDA_BUILD_ALL_TESTS=ON`、未开 `GPU_MULTIGRID_DOUBLE`。
- 2026-12-16 实测：库目标链接完成于 05:31，`libquda.so` 346,376,000 B，
  sha256 `0ef07a6031e43d877d12a3bc3fcb380cb549cf9a47d940d7b26b4e47b4f33dc1`；
  `strings` 含 `1.1.0--gfx906`；`ldd` 无缺失。测试可执行目标未构建
  （`quda` 目标完成后手动停止上层编译以节约登录节点资源）；仅用
  `cmake -P ~/quda-build/quda-build-full/lib/cmake_install.cmake` 安装
  库/头/cmake 配置。复现与完整结果见 `logs/v202612160545.txt`。
- **登录节点配额坑（2026-12-16 实测）**：个人 cgroup 为 2 CPU / 4 GB
  （`cpu.cfs_quota_us=200000`、`memory.limit_in_bytes=4294967296`）；
  QUDA `-j8` 会被 OOM kill，`-j16` 更不可行。用 `-j2`（`QUDA_BUILD_JOBS=2`），
  CUDA/DCU 库重建同样 `PYQCU_BUILD_JOBS=2`；需更高并行度须先放开配额。
- 使用满血库（显式覆盖，勿与旧前缀混用）：

  ```bash
  export QUDA_PATH="$HOME/quda-build/quda-install-full"
  export LD_LIBRARY_PATH="$QUDA_PATH/lib:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$HOME/quda-build/pyquda-full-site:/work/home/ac9rhm6bgh/PyQCU:${PYTHONPATH:-}"
  export PYQCU_QUDA_ARRAY_BACKEND=torch
  export UCX_MODULES=-cuda
  # 对齐 best-config / full tuned QUDA 对照（2026-12-17 起强制）：
  export QUDA_ENABLE_TUNING=1
  export QUDA_RESOURCE_PATH="$HOME/quda-build/quda-resource-full"
  # benchmark_quda_lime_mpi.py 加 --quda-tuning --warmups 1（首轮 warmup 完成/加载
  # QUDA autotune，steady 为 post-tune）；保留 tunecache.tsv 与 Logs 的
  # "Saving N sets"/"Loaded N sets of cached parameters" 作为证据。
  # 2026-12-17 PM 第二次纠正：还必须 --max-iter 5000，且把 --solve-tol
  # (5e-7 c64 / 5e-9 c128) 与严格验收 --tol (1e-6 / 1e-8) 分开；否则旧
  # 1000-it 上限或 1e-6/1e-8 边界停止会让独立真残差超门。汇总必须记录
  # true_final_residual / final_iterations；qcu_mg_smallE_* 是假 MG，已剔除。
  # 旧 QUDA_ENABLE_TUNING=0 只是历史 tune-off（禁止称“满血 tuned QUDA”）。
  ```

- DCU 冒烟/4-rank 验证（2026-12-16 作业 75878201 / 75878245，L24×64 raw
  LIME + point 源，全部 PASS）：1-rank c64 BiCG 18 it / 0.1780 s /
  6.29e-07，c128 BiCG 22 it / 0.6243 s / 9.88e-09，c64 MG 4 it / 0.3387 s /
  3.99e-07，c128 MG 6 it / 0.5525 s / 6.29e-10；4-rank c64 BiCG 17 it /
  0.0669 s，c128 mixed BiCG（`--sloppy-precision single`）22 it / 0.0935 s，
  c64 MG 4 it / 0.1322 s，c128 MG 6 it / 0.2066 s。Kunshan stab75 参考对照
  与口径差异见 `logs/v202612160545.txt` §0。
