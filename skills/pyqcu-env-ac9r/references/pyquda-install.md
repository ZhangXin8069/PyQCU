# PyQUDA 0.10.54 在 AC9R 的安装与 DCU 绑定

本文件是 **从零重建 PyQUDA** 的权威步骤，也是排错手册。所有命令都在 2026-12-01 实际执行过。

## 1. MPI ABI 必须与 mpi4py 一致

`mpi4py` 链接的是 **conda 的 Open MPI 5.0.11**（`libmpi.so.40`）：

```bash
$ ldd "$CONDA_PREFIX/lib/python3.10/site-packages/mpi4py/MPI.cpython-310-x86_64-linux-gnu.so" | grep libmpi
        libmpi.so.40 => /work/home/ac9rhm6bgh/miniforge3/lib/libmpi.so.40
```

而集群模块提供的是 `mpi/hpcx/gcc-7.3.1`、`mpi/intelmpi/*` 等**另一套 MPI**。
QUDA 若用后者构建，PyQUDA 运行时会因 MPI ABI 冲突直接 abort。

因此 QUDA 构建必须显式指定 conda 的 MPI 编译器（见 `quda-build.md` §9 的
`-DMPI_C_COMPILER="$CONDA_PREFIX/bin/mpicc"`）。验收：

```bash
python -c "from mpi4py import MPI; print(MPI.get_vendor(), MPI.Get_library_version()[:60])"
# ('Open MPI', (5, 0, 11)) Open MPI v5.0.11 ...
```

## 2. 为什么不能直接 `pip install pyquda`

PyPI 上 `PyQUDA` 只有 sdist（`pyquda-0.10.54.tar.gz`，175 kB），**没有任何平台的 wheel**。
`pip install pyquda` 必然走源码构建，需要 Cython、numpy、一棵完整的 QUDA 树。

**关键限制**：计算节点**无外网**。实测：

```text
WARNING: Retrying ... HTTPSConnection(host='pypi.org', port=443):
  Failed to establish a new connection: [Errno 101] Network is unreachable
ERROR: Could not find a version that satisfies the requirement pyquda (from versions: none)
```

所以必须**在登录节点预下载**，再用 `--no-index --find-links` 离线安装：

```bash
cd ~/quda-build/wheels
python -m pip download --no-deps --no-build-isolation -d . pyquda
python -m pip download --no-deps -d . "cython>=3.0" setuptools wheel numpy packaging fastrlock
```

`fastrlock` 是 `cupy-rocm` 的依赖（虽然最终不装 cupy，留着无害）。

## 3. pycparser 包装器：quda.h 是 C++ 头

`setup.py` 用 **pycparser**（只支持纯 C 语法）解析 `quda.h` 来生成 `.pxd`。
但 `quda.h` 是 C++ 头，pycparser 会连续失败于四处：

| 问题 | 原始报错 |
|---|---|
| `<vector>` 找不到 | `fatal error: vector: No such file or directory` |
| `fake_libc_include` 与真实 C++ 头冲突 | `os_defines.h:44:19: error: missing binary operator before token "("` |
| `extern "C" {` 保留 | `enum_quda.h:8:1: before: "{"` |
| `std::vector<void*>` | `quda.h:1305:22: before: :` |
| 默认实参 `=nullptr` | `quda.h:1326:69: before: =` |

解法是一个预处理包装器 `~/quda-build/bin/pycparser-cpp.sh`：

```sh
#!/bin/sh
set -eu
: "${PYCPARSER_FAKE_LIBC:?需要设置 PYCPARSER_FAKE_LIBC}"
: "${PYQUDA_CSTUB:?需要设置 PYQUDA_CSTUB}"

args=""
for a in "$@"; do
    case "$a" in
        -I*fake_libc_include*) ;;          # 丢弃 pycparser 注入的假头
        *) args="$args $a" ;;
    esac
done

/usr/bin/cpp -nostdinc -E -I"$PYCPARSER_FAKE_LIBC" -I"$PYQUDA_CSTUB" $args 2>/dev/null \
    | sed -E \
        -e 's/std::vector<[^<>]*(<[^<>]*>[^<>]*)*>/void */g' \
        -e 's/=[[:space:]]*nullptr//g'
```

三要素：

1. **丢弃 `fake_libc_include`**：它的假 `stdio.h` 与真实 C++ 头混用会在
   `os_defines.h` 的 `__GLIBC_PREREQ` 处炸。
2. **以 C 模式预处理**（`-nostdinc` + 只挂回 `fake_libc_include`）：`__cplusplus` 未定义，
   `extern "C" { ... }` 会被 `#ifdef __cplusplus` 直接排除，花括号自然平衡。
   不要用 `-x c++`——那会保留 `extern "C"` 反而破坏解析。
3. **`std::vector<T>` → `void*`、去掉 `=nullptr`**：这两处是 C++ 专属语法。

配套的 `$PYQUDA_CSTUB` 是个只含空文件 `vector` 的目录
（`~/quda-build/include-stub/`），满足 `#include <vector>`。

`setup.py` 通过 `os.environ["CC"]` 选择预处理器：

```python
cpp_path=os.environ["CC"] if "CC" in os.environ else "cc",
```

## 4. `CC` 会同时被当作编译器：必须用双模式包装器

这是最容易踩的坑。`setup.py` 里 `CC` 只用于 pycparser 的预处理，但 **distutils 同时把
`CC` 当作真正的编译器和链接器**。若 `CC` 直接指向上面的预处理包装器，编译出来的
`.o` / `.so` 全都不存在：

```text
/work/home/ac9rhm6bgh/quda-build/bin/pycparser-cpp.sh -c pyquda_comm/src/pointer.c -o .../pointer.o
/work/home/ac9rhm6bgh/quda-build/bin/pycparser-cpp.sh -shared ... pointer.o -o .../pointer.cpython-310-...so
error: can't copy 'build/lib.../pointer.cpython-310-x86_64-linux-gnu.so': doesn't exist
```

解法：`~/quda-build/bin/cc-dual.sh`，按是否带 `-E` 分流。

```sh
#!/bin/sh
for a in "$@"; do
    case "$a" in
        -E) exec "$HOME/quda-build/bin/pycparser-cpp.sh" "$@" ;;
    esac
done
exec "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc" "$@"
```

设置 `CC=~/quda-build/bin/cc-dual.sh` 后，`build_ext rc=0`，三个扩展全部生成。

## 5. 必须开构建隔离

用 `--no-build-isolation` 时，源码包里预置的陈旧 `pointer.c` 会被直接复用，
最终**缺 `pyquda_comm/pointer*.so`**（安装"成功"但 `import pyquda_comm.pointer` 报
`ModuleNotFoundError`）。必须让隔离环境的 Cython 重新生成：

```bash
python -m pip install --no-index --find-links ~/quda-build/wheels --no-cache-dir --no-deps pyquda
```

`--find-links` 提供 build-system 要求的 `setuptools / wheel / Cython / numpy`
（外加 `packaging`，否则报 `Could not find a version that satisfies the requirement
packaging>=24.0 (from wheel)`）。

更稳妥的做法是绕过 pip 直接构建（本技能采用）：

```bash
tar -xzf ~/quda-build/wheels/pyquda-0.10.54.tar.gz -C "$WORK"
cd "$WORK/pyquda-0.10.54"
export QUDA_PATH=~/quda-build/quda-install
export PYCPARSER_FAKE_LIBC=...   # pycparser 的 fake_libc_include
export PYQUDA_CSTUB=~/quda-build/include-stub
export CC=~/quda-build/bin/cc-dual.sh
python setup.py build_ext --inplace      # 期望 rc=0
python -m pip install --no-index --find-links ~/quda-build/wheels --no-deps .
```

## 6. `malloc_quda` 不是 Python 扩展

验证时**不要** `import pyquda.malloc_quda`，它会报：

```text
ImportError: dynamic module does not define module export function (PyInit_malloc_quda)
```

原因：`pyquda/src/malloc_quda.cpp` 全文只有

```cpp
extern "C" {
void *cupy_malloc(void *param, size_t size, int device) { return pool_device_malloc(size); }
void cupy_free(void *param, void *ptr, int device) { pool_device_free(ptr); }
void *torch_malloc(size_t size, int device, void *stream) { return pool_device_malloc(size); }
void torch_free(void *ptr, int device, void *stream) { pool_device_free(ptr); }
}
```

它是给 CuPy/PyTorch 分配器用的 C 回调，本来就没有 `PyInit_` 符号。
PyQUDA 在 `init()` 里通过 `ctypes.cast(getattr(malloc_quda, f"{backend}_malloc"), c_void_p)`
取它，不需要 import。

正确的最小验证：

```bash
python -c "
import pyquda, os
print('pyquda', pyquda.__version__)
import pyquda_comm.pointer as p
print('pointer.so', os.path.basename(p.__file__))
import pyquda.quda as q
print('quda.so OK')
from mpi4py import MPI
print('MPI', MPI.get_vendor()[0])
"
```

## 7. DCU 后端只能走 torch，不能用 CuPy

PyQUDA 支持三种 GPU 后端（`pyquda_comm/array.py`）：`numpy` / `cupy` / `dpnp` / `torch`。

**CuPy 不可用**。`cupy-rocm-5-0` 的预编译二进制要求符号版本 `hip_4.3`：

```text
ImportError: /public/software/compiler/dtk-25.04.2/lib/libamdhip64.so.5:
  version `hip_4.3' not found (required by .../cupy_backends/cuda/api/runtime...so)
```

实测 DTK 的 `libamdhip64.so.5` 只导出 `HIP` 一个版本节点：

```bash
readelf -V $DTKROOT/lib/libamdhip64.so.5 | grep -E 'Name:|File:' | head
#   Name: HIP
```

**torch 可用**（`pyquda_comm/array.py` 的 torch 分支要求 `torch.version.hip is not None`）：

```python
elif backend == "torch":
    if backend_target == "hip":
        assert torch.version.hip is not None
        getDeviceCount = lambda: torch.cuda.device_count()
        setDevice = lambda device: torch.set_default_device(f"cuda:{device}")
```

所以调用方式固定为：

```python
from pyquda import init
init([1, 1, 1, 1], backend="torch", backend_target="hip")
```

## 8. DTK torch 的 libssl.so.1.1 问题

`/public/software/apps/DeepLearning/whl/dtk-24.04/pytorch/torch2.1/py310/` 下的
`torch-2.1.0+das1.0+...whl` 有两个坑：

### 8.1 wheel 文件名不是合法 PEP 440 版本

```
torch-2.1.0+das1.0+git00661e0.abi0.dtk2404-cp310-cp310-manylinux2014_x86_64.whl
```

版本段有两个 `+`，`packaging.version.Version` 判 `InvalidVersion`，pip 在解析阶段就拒绝：

```text
ERROR: Invalid wheel filename (invalid version):
  'torch-2.1.0+das1.0+git00661e0.abi0.dtk2404-cp310-cp310-manylinux2014_x86_64'
```

wheel 内部 `METADATA` 的 `Version:` 是合法值 `2.1.0+git00661e0.abi0.dtk2404`，
只是**文件名**多了 `das1.0+`。用软链接改名即可（不必复制 447 MB，也不必动只读的 `/public`）：

```bash
ln -s "/public/.../torch-2.1.0+das1.0+git00661e0.abi0.dtk2404-cp310-cp310-manylinux2014_x86_64.whl" \
      "torch-2.1.0+git00661e0.abi0.dtk2404-cp310-cp310-manylinux2014_x86_64.whl"
python -m pip install --no-index --find-links . "torch==2.1.0+git00661e0.abi0.dtk2404"
```

`--no-index` 很重要：`--find-links` 默认还会去 PyPI 找"看起来更新"的 `2.1.0`。

### 8.2 缺 libssl.so.1.1

```text
ImportError: libssl.so.1.1: cannot open shared object file: No such file or directory
```

系统只有 `/usr/lib64/libssl.so.1.0.2k` 与 conda 的 `libssl.so.3`。修法：

```bash
mamba create -y -p ~/quda-build/openssl11 "openssl=1.1"
export LD_LIBRARY_PATH="$HOME/quda-build/openssl11/lib:$LD_LIBRARY_PATH"
```

`env.sh` 已用 `OPENSSL11_PREFIX` 自动处理（见 `SKILL.md` 快速套用）。

## 9. 标准安装流程（已验证）

```bash
# 登录节点
source ~/env.sh                      # DTK 25.04.2 + openssl11 + QUDA_PATH
export QUDA_PATH="$HOME/quda-build/quda-install"
test -f "$QUDA_PATH/lib/libquda.so" || echo "先构建 QUDA"

# 独立 venv（--system-site-packages 继承 base 的 numpy/mpi4py/h5py/pyquda）
python -m venv --system-site-packages ~/quda-build/venv-torch
python -m pip install --no-index --find-links ~/quda-build/wheels \
    "torch==2.1.0+git00661e0.abi0.dtk2404"
```

PyQUDA 本体装在 **base**（venv 继承可见），扩展在计算节点构建：

```bash
sbatch ~/quda-build/build-pyquda-ext.sh
```

## 10. 三套 soname 的共存条件（本技能的核心结论）

| 组件 | 依赖 |
|---|---|
| DTK torch 2.1.0 | `libhipblas.so.0`、`librocblas.so.0` |
| PyQUDA `quda` 扩展（按 25.04.2 编） | `libhipblas.so.2`、`librocblas.so.4`、`libhipfft.so.0`、`libamdhip64.so.5` |

| DTK | `.so.0` | `.so.2` / `.so.4` | 可否共存 |
|---|---|---|---|
| 24.04.3 | ✅ | ❌ | 否 |
| **25.04.2** | ✅ | ✅ | **是** |

这就是必须把 DTK 统一到 25.04.2 的原因。**不要**试图用 24.04.3 编 PyQUDA 扩展——
clang 15 会段错误（`quda-build.md` §11）。

## 11. 失败模式速查

| 现象 | 根因 | 修法 |
|---|---|---|
| `fatal error: vector: No such file` | pycparser 以 C 模式找不到 C++ 头 | `PYQUDA_CSTUB` 放空 `vector` |
| `missing binary operator before token "("` | `fake_libc_include` 与真实头混用 | 包装器里丢弃该 `-I` |
| `enum_quda.h:8:1: before: "{"` | `extern "C"` 被保留 | 用 C 模式预处理，别用 `-x c++` |
| `'QudaFFTSymmType' is not a type identifier` | QUDA 头太旧（2020 版） | 重建 QUDA |
| `can't copy ... pointer*.so: doesn't exist` | `CC` 是纯预处理脚本 | 用 `cc-dual.sh` |
| `ModuleNotFoundError: pyquda_comm.pointer` | 用了 `--no-build-isolation` | 开隔离或 `setup.py build_ext` |
| `PyInit_malloc_quda` 缺失 | 它不是扩展模块 | 不要 import 它 |
| `version 'hip_4.3' not found` | cupy-rocm 与 DTK HIP 版本不符 | 改用 torch 后端 |
| `libssl.so.1.1: cannot open` | DTK torch 的 openssl 依赖 | openssl=1.1 前缀 |
| `libhipblas.so.2: cannot open` | DTK 版本不对 | 统一到 25.04.2 |
| `Invalid wheel filename (invalid version)` | wheel 名有两个 `+` | 软链接改名 |

## 12. 验收

```bash
# 登录节点（不碰 DCU）
python -c "import pyquda; print(pyquda.__version__)"        # 0.10.54
python -c "import pyquda_comm.pointer as p; print(p.__file__)"
ls "$HOME/quda-build/venv-torch/lib/python3.10/site-packages/torch/version.py"

# 计算节点（sbatch）
sbatch ~/quda-build/verify-env-final.sh
# 期望尾部：
#   >>> PyQUDA + QUDA + DCU OK
#   DCU: Z100SM  sum = 4.0
#   rc=0
```
