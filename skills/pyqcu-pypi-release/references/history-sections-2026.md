## 0.1.21 发布就绪实测（2026-12-03）

### 门禁结果

```
$ python -m pyqcu.testing.release_check --offline
[PASS] sdist exists: dist/pyqcu-0.1.21.tar.gz
[PASS] sdist no testing: pyqcu/testing is absent
[PASS] sdist ships pyqcu.test: 22 modules incl. __init__.py
[PASS] sdist no binaries: no .so/.o/.dylib members
[PASS] sdist native sources: KUPL and CUDA sources present
[PASS] sdist no home paths: SOURCES.txt has no absolute home path
[PASS] sdist Chinese README: README.zh-CN.md is present
[SKIP] twine check: twine not installed
[PASS] bilingual blocks: all pages match
[PASS] docs examples: total: ok=30 skipped=8 failed=0
[SKIP] sphinx en: sphinx not installed
[SKIP] sphinx zh: sphinx not installed

10/10 checks passed, 3 skipped
```

> **2026-12-07 起口径变化**：上面的 3 个 SKIP 在新门下为 **gate FAIL**；
> 发布解释器必须同时装好 twine 与 Sphinx，不能再用“另一个解释器补齐”
> 代替同一次 13/13。

sdist：`pyqcu-0.1.21.tar.gz`，1,149,331 字节，
sha256 前缀 `5157b6150794f480eaefd5c3`。

### 版本号必须一次改 10 处

`0.1.20` 已占 PyPI，改版本时**同一个提交**必须改完：

| 文件 | 行 |
|---|---|
| `pyqcu/__init__.py` | 3 |
| `pyproject.toml` | 11 |
| `docs/en/conf.py` | 13 |
| `docs/zh/conf.py` | 13 |
| `docs/en/overview.md` | 15 |
| `docs/zh/overview.md` | 13 |
| `docs/en/install.md` | 104, 131 |
| `docs/zh/install.md` | 95, 122 |

**`install.md` 里的 4 条 `assert ... == "0.1.20"` 是最容易漏的**——
它们是文档安装校验，不同步改就会自相矛盾失败。

`docs/{en,zh}/install.md` 里的 "since 0.1.20" 是**历史陈述**，不要改。

### `release_check` 的两个必备前提

1. **pytest 不能是硬依赖**：`pyqcu/testing/__init__.py` 曾无条件
   `import pytest`，导致无测试运行器的发布机整个包导入失败，
   而 `release_check` 就在这个包里。已改可选导入。
2. **缺工具应报 SKIP 而非 FAIL**：Sphinx/twine 未安装时 `record()`
   现在接受 `None` 并打印 `SKIP`，否则"没装检测器"看起来和
   "文档构建失败"一样。

### 仍未验证（不得声称通过）

- `twine check`（twine 未安装）
- Sphinx HTML 构建 en/zh（sphinx 未安装）
- `pytest pyqcu/testing`（pytest 未安装）
- wheel 构建（只做了 sdist）
- DCU 上的 tier-0（登录节点无设备，3 个 cuda 用例 SKIP）


## 0.1.21 已发布（2026-12-03）

### 三端同 hash 核验

```
本地 main    a168133c942f39af2dc80f7841550cee774b6c9c
本地 dev148  a168133c942f39af2dc80f7841550cee774b6c9c
远端 main    a168133c942f39af2dc80f7841550cee774b6c9c
远端 dev148^{}  a168133c942f39af2dc80f7841550cee774b6c9c   (tag object a787c172)
```

- PyPI：https://pypi.org/project/pyqcu/0.1.21/
- 文件：`pyqcu-0.1.21.tar.gz`，1,149,331 B（与本地 `dist/` 字节数一致）
- GitLab：`1e9fed1e..a168133c  main -> main`，`* [new tag] dev148`

### 上传命令（本机可用）

```bash
data/tmp/venv-release/bin/python -m twine upload \
    dist/pyqcu-0.1.21.tar.gz -u __token__ -p "$PYPI_ZHANGXIN8069_API_KEY"
```

**本机 `python3` 里没有 twine**，必须用 `data/tmp/venv-release/bin/python`；
API key 已在环境变量 `PYPI_ZHANGXIN8069_API_KEY`，不要写进 `~/.pypirc`。

### 标签 follow 链的实际顺序

`dev147 → test42 → dev148`。

`test42` 指向 `fc9339bf`（在 `dev147` 之后），所以 `dev148` 的 follow 必须写
`follow test42` 而不是 `follow dev147`。先打 `dev148` 再用
`tag-chain.sh --check` 会报 `[FIX] dev148: follow dev147 -> follow test42`，
用 `git tag -a dev148 -F - --force` 重写注释即可（标签尚未推送时安全）。

### 仍未处理的历史项（不属本次发布）

- `[BLOCK] bug45`：peeled commit 不是 `dev106` 的祖先，无可验证共同祖先。
  已书面接受，不为变绿而改写。
- `[FIX] test42: follow test41 -> follow dev147`：`test42` **已推送**，
  改写需 `tag-chain.sh --repair --apply --remote origin --confirm-remote-rewrite`
  并单独授权。
- `[BRANCH] dev72→bug30`、`dev109→dev110`：合法并行分支，检查器已标 `[BRANCH]` 保留。


## 本机（AC9R）发布门的 MPI 陷阱（2026-12-05）

`release_check --offline` 的 `docs examples` 项需要**执行**文档代码块，
其中 `import pyqcu` 会拉起 mpi4py → MPI 初始化。本机有两个坑：

1. **`source ~/env.sh` 导出的 `LD_LIBRARY_PATH` 会破坏 MPI。**
   实测：`import mpi4py.MPI` 在 source 后 SIGSEGV
   （`Address not mapped`），在 `env -u LD_LIBRARY_PATH` 下正常。
   `env.sh` 为了 DTK/conda 的 GLIBCXX 把 conda lib 前置，副作用是
   MPI 的运行时解析错位。
   → 跑发布门时用 `env -u LD_LIBRARY_PATH`。

2. **`data/tmp/venv-release` 的 mpi4py 与本机 MPI 运行时不匹配。**
   纯净 `LD_LIBRARY_PATH` 下仍 `orte_init failed`。
   → 用 `~/miniforge3/bin/python` 跑 `release_check` / `docs_examples`；
   venv 只用于 `twine` / `sphinx`（它们不需要 MPI）。

实测组合（2026-12-05，0.1.22）：

```bash
# 发布门的静态项 + docs examples + 自检
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  ~/miniforge3/bin/python pyqcu/testing/release_check.py --offline
# → gate FAIL: 3 skipped (twine/sphinx 缺装)；发布须在同一解释器装齐
#    twine+sphinx，或先看下面的 venv 做法

# 文档代码块（单独确认）
env -u LD_LIBRARY_PATH PYTHONPATH="$PWD" \
  ~/miniforge3/bin/python pyqcu/testing/docs_examples.py --keep-going
# → total: ok=30 skipped=8 failed=0

# 需要 twine/sphinx 的项走 venv
data/tmp/venv-release/bin/python -m twine check dist/pyqcu-<ver>.tar.gz
# → PASSED
data/tmp/venv-release/bin/python -m sphinx -b html -W docs/en <out>   # exit=0
data/tmp/venv-release/bin/python -m sphinx -b html -W docs/zh <out>   # exit=0
```

三项合起来在**同一个解释器**里才是 13/13。2026-12-07 起 SKIP 默认使
gate FAIL：要么在发布解释器装齐 twine+Sphinx（推荐），要么明确使用
`--allow-skips` 记录“未验证”的缺口；不得把跨解释器的结果拼成 13/13。
