# PyQUDA 0.10.54 在 BSCC 的安装与绑定

本文件是 **从零重建** 的权威步骤，也是排错手册。所有命令都在 2026-12-01 实际执行过。

## 1. 为什么不能直接 `pip install PyQUDA`

PyPI 上 `PyQUDA` 只有 sdist（`pyquda-0.10.54.tar.gz`，175 kB），**没有 aarch64 或
任何平台的二进制 wheel**：

```bash
python -m pip download PyQUDA==0.10.54 --no-deps --only-binary :all: -d /tmp/wheelchk
# ERROR: Could not find a version that satisfies the requirement PyQUDA==0.10.54 (from versions: none)
```

所以 `pip install PyQUDA` 必然走源码构建，需要 `Cython`、`numpy`、可用的 `nvcc`，
以及一棵**带 `include/` 的 QUDA 树**。

## 2. 构建期 `QUDA_PATH` 决定一切

`setup.py` 的行为（0.10.54，逐行核对）：

```python
if "QUDA_PATH" in os.environ:
    quda_path = os.path.realpath(os.environ["QUDA_PATH"])
    build_pyquda_pyx(os.path.dirname(__file__), quda_path)   # 把 QUDA 头文件生成 .pxd
    ...
    Extension(name="pyquda.quda",
              include_dirs=[os.path.join(quda_path, "include"), ...],
              library_dirs=[os.path.join(quda_path, "lib")],
              libraries=["quda"],
              extra_link_args=[f"-Wl,-rpath={os.path.join(quda_path, 'lib')}"])
```

推论（每一条都会造成实际故障）：

- **`QUDA_PATH` 必须指向带 `include/quda.h` 的树**。仓库的 `data/quda-qio-install`
  只有 `lib/cmake/`，缺 `libquda.so` 与 `include/`，用它构建会失败。
- **构建期的树路径被写进 RPATH**。装完再 `export QUDA_PATH=另一棵树` 不会改变扩展
  实际链接的库；换树必须重装。
- **头文件版本必须与 PyQUDA 的 `.pxd` 匹配**。QUDA develop 分支多出/改名了若干枚举
  与函数，Cython 编译会失败（见 §4）。

## 3. 标准安装流程（已验证）

```bash
cd ~/PyQCU
export QUDA_PATH="$PWD/data/quda-a100-install"     # 必须与运行期一致
test -f "$QUDA_PATH/lib/libquda.so" && test -f "$QUDA_PATH/include/quda.h" || echo "树不完整"

python -m pip install --no-build-isolation --no-deps "PyQUDA==0.10.54"
python -m pip install --no-deps "pyquda-utils==0.10.54.post0"
```

为什么这两个参数：

- `--no-build-isolation`：隔离环境里没有 Cython/numpy 时构建会失败；本机 `qcu` 环境
  两个都有（Cython 3.3.0、numpy 2.4.6）。
- `--no-deps`：`mpi4py`/`numpy` 已装好，避免 pip 重新解析并可能降级。

`pyquda-utils` 单独装且**版本必须配套**（主次版本相同）：它提供
`core.LatticeInfo`、`core.getWilson`、`core.getClover`，而
`pyqcu/testing/simple/*.py` 的新 API 路径全靠它们。缺它时驱动报
`ModuleNotFoundError: No module named 'pyquda_utils'`。

验收（登录节点可做，不碰 GPU）：

```bash
python -c "import pyquda, pathlib; print(pyquda.__version__, pathlib.Path(pyquda.__file__).parent)"
# 0.10.54 /home/bingxing2/home/scx8080/.conda/envs/qcu/lib/python3.11/site-packages/pyquda

python - <<'PY'
import importlib
for m in ("pyquda", "pyquda.field", "pyquda.enum_quda", "pyquda_utils"):
    importlib.import_module(m); print(m, "OK")
PY
```

**预期失败**：`pyquda.dirac` 与 `pyquda_utils.core` 在登录节点会以
`ImportError: libcuda.so.1: cannot open shared object file` 失败。这是驱动缺失，不是
安装错误；它们在计算节点正常。

真实安装记录：

```
Created wheel for PyQUDA: pyquda-0.10.54-cp311-cp311-linux_aarch64.whl
  size=464622 sha256=9ca689f2a0d13d329c31639c9fa052c25f36f526582d0192d836310794e4ab60
Successfully installed PyQUDA-0.10.54
Successfully installed pyquda-utils-0.10.54.post0
```

安装后扩展指纹：

```
pyquda/quda.cpython-311-aarch64-linux-gnu.so   832,920 B
sha256 8167c1e16a3c02a0508d8e912fac716f46e90b343f04626fa02302c623040a18
RPATH  /home/bingxing2/home/scx8080/.conda/envs/qcu/lib:/home/bingxing2/home/scx8080/data/pyqcu-data-v20261029/quda-a100-install/lib
```

## 4. 失败模式 A：用 14 位精度的 develop 树重建

尝试：

```bash
export QUDA_PATH=$HOME/lib/quda-develop/build     # QUDA_PRECISION=14
python -m pip install --no-build-isolation --no-deps --force-reinstall "PyQUDA==0.10.54"
```

结果（实测）：

```
Error compiling Cython file:
pyquda/src/quda.pxd:1131:38: 'QudaFermionSmearType' is not a type identifier
ERROR: Failed building wheel for PyQUDA
```

原因：develop 分支的 `quda.h` 与 0.10.54 生成期 `.pxd` 的枚举/签名不一致。**不要**
为了让精度位包含 half 而去换这棵树；正确做法是 §5。

## 5. 失败模式 B：`QUDA_PRECISION=12` 与 PyQUDA 默认精度组冲突

现象（计算节点，作业 `1736871`）：

```
ERROR: QUDA_PRECISION=12 does not enable 2 precision (rank 0, host ..., instantiate.h:490
  in constexpr void quda::instantiatePrecision2(...) [with Apply = quda::GaugeCopy; T = double])
      last kernel called was (name=cudaMemset,...,gauge_field.cpp,228)
```

机理链：

1. `QUDA_PRECISION` 是位掩码：quarter=1、half=2、single=4、double=8；
   本机树是 `12` = single + double，**没有 half**。
2. PyQUDA `pyquda/dirac/general.py` 的 `_precision["invert"]` 默认是
   `(double, half, half, half, double)`（cuda, sloppy, refinement_sloppy,
   precondition, eigensolver）。
3. `WilsoDirac.__init__` / `CloverWilsonDirac.__init__` 调用 `self.setPrecision()`（无参数），
   即把上表写进 `gauge_param`/`invert_param`。
4. `loadGauge` 按 `cuda_prec_sloppy=HALF` 实例化 `GaugeCopy<double>` 的 half 版本，
   QUDA 发现库里没编译 half，直接 abort。

修复（已提交到驱动，`pyqcu/testing/simple/quda_bistabcg.py:313-325`）：

```python
from pyquda.enum_quda import QudaPrecision
double = QudaPrecision.QUDA_DOUBLE_PRECISION
dirac.setPrecision(cuda=double, sloppy=double, refinement_slopy=double,
                   precondition=double, eigensolver=double)
dirac.gauge_param.cpu_prec = double
```

两点必须同时做：

- 五个槽全覆盖，漏一个仍会在对应阶段 abort；
- `gauge_param.cpu_prec` 单独设：PyQUDA 用它决定 QDP 序 gauge 输入的元素类型，
  只看 device 精度不够。

选 `DOUBLE` 而不是 `SINGLE` 的原因：驱动的 host 场是 `complex128`
（`info.evenodd(qdp_gauge.astype(np.complex128), True)`），DOUBLE 与数据一致；
`SINGLE` 虽然也在编译集内，但会引入精度损失且与既有性能记录不可比。

替代路线及其边界：

| 方案 | 可行性 | 说明 |
|---|---|---|
| 驱动内钉精度（本仓库采用） | ✅ 已验证 | 不改 QUDA 树，不改 PyQUDA |
| 换 `QUDA_PRECISION=14` 的树 | ❌ 本机不可行 | 唯一 14 位树是 develop 分支，`.pxd` 不兼容 |
| 重建仓库 QUDA 树为 14 位 | ⚠️ 理论可行 | 需要完整重编译 QUDA，会改变既有性能证据的身份，慎用 |

## 6. 失败模式 C：旧 PyQuda 0.3.2 通过 `PYTHONPATH` 接管

现象（作业 `1736854`）：

```
/home/bingxing2/home/scx8080/lib/PyQuda-master/pyquda/pyqu.cpython-311-aarch64-linux-gnu.so:
  undefined symbol: dslashQcu
pyquda.init FAILED
...
S4 exit=139      # 随后 driver 走 0.3.x 路径，Segmentation fault
```

机理：

- `sbatch` 把提交者 shell 的环境带进作业。若 `PYTHONPATH` 含
  `~/lib/PyQuda-master`，`import pyquda` 命中 **0.3.2** 源码树；
- 0.3.2 的 `pyqcu` 扩展要求 `libqcu.so` 导出 `dslashQcu`，当前 CUDA 库没有该符号；
- 驱动的 `_pyquda_api()` 探测顺序是 `pyquda_utils.core` → `pyquda.core`。0.3.2 有
  `pyquda.core`，于是返回 `"pyquda"` 并进入 `_solve_case_old()`；
- 该路径在 0.3.2 与当前库 ABI 上不可用，最终 SIGSEGV。

修复：

```bash
unset PYTHONPATH                 # 作业脚本第一行
source ~/env.sh                  # 让 env.sh 重建干净的 PYTHONPATH
```

并在家目录 `env.sh` 中删掉 `export PYTHONPATH=${HOME}/lib/PyQuda-master:${PYTHONPATH}`。

判定安装是否被遮蔽：

```bash
python -c "import pyquda; print(pyquda.__file__)"   # 必须含 site-packages
```

## 7. 与 `pyqcu/testing/simple/` 驱动的配合

驱动对两种 API 布局都支持，顺序是：

1. `pyquda_utils.core` + `pyquda.field.LatticeFermion/LatticeGauge` → `api="pyquda_utils"`（0.10.x，本机路径）
2. `pyquda.core` + `pyquda.field` → `api="pyquda"`（0.3.x 兼容路径，本机不可用）

两者都要求 `torch.cuda.is_available()` 为真，否则返回 `None`，驱动报
`{"status":"SKIP","reason":"PyQUDA/CUDA unavailable"}` 且 `exit=0`——这是**输入缺失**，
不是数值失败。

仓库自己的 QUDA 树选择在 `pyqcu/testing/simple/_common.py::configure_quda_runtime`：
候选顺序是 `$QUDA_INSTALL` → `data/quda-sm70-install` → `data/quda-double-install`。
本机后两者都不存在，所以 `$QUDA_INSTALL` **必须**由家目录 `env.sh` 提前钉住，否则返回
`None`。

## 8. 重装 checklist

```bash
# 1. 清场
unset PYTHONPATH
source ~/env.sh
export QUDA_PATH="$HOME/PyQCU/data/quda-a100-install"

# 2. 卸载旧版（含 0.3.x 残留在 site-packages 的情形）
python -m pip uninstall -y PyQUDA PyQUDA-Utils

# 3. 重装
python -m pip install --no-build-isolation --no-deps "PyQUDA==0.10.54"
python -m pip install --no-deps "pyquda-utils==0.10.54.post0"

# 4. 静态验收
python -c "import pyquda,pyquda_utils;print(pyquda.__version__, pyquda_utils.__version__)"

# 5. 提交冒烟作业（见 job-templates.md），期望 status=PASS
```
