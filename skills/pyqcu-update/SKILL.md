---
name: pyqcu-update
description: 当需要对 PyQCU 的 skills、docs、代码注释或 ABI/类型存根做查缺补漏与纠错审计（核对计数、默认值、协议、版本边界与交叉引用，修正错误或过时陈述并保持技能契约与审计通过）时使用。
---
# pyqcu-update — 查缺补漏与纠错审计

## 何时读取

- 用户要求“检查/复核/更新全部 skills、docs、代码注释”，或修正过时描述；
- 准备同步一个新的默认配置、ABI 入口、协议字段、构建参数后，需要清理全库引用；
- 怀疑某份文档/技能与当前源码、测试或日志对不上，或发现同一事实在多处漂移；
- 发生“误判/漏判/引用旧结论”后，需要把教训固化为可执行流程。

本技能不改变代码语义、数值判据、任务书目标、作业资源上限或提交/推送规则。
历史报告（`logs/**`、tag 归档、history reference）保留原始记录与窗口；只修正
“当前事实/现行建议”的表述，或给历史段加明确的时点范围说明。

## 核心原则

1. **先取证，后下结论**：所有计数、默认值、路径、命令行选项以当前仓库源码与
   实际命令输出为准；记忆、旧 skill、旧日志、旧任务书都只是线索，不是证据。
2. **区分现行规则与历史记录**：历史表可以保留，但必须写清日期/生成器版本/
   配置/rank/硬件/状态；不能让历史数字看起来像现行默认值或通用最优。
3. **单一权威源**：同一事实只保留一个权威位置，其余处写最小摘要或相对链接；
   发现双源漂移时先确定权威源，再同步引用与索引。
4. **修表述也要修载体**：技能里声明为硬性不变量的东西（例如 `qcu.pxd` 与
   `qcu_api.pxd` 逐字节一致、`qcu.pyi` 覆盖全部入口）若实际已漂移，应修载体并
   跑对应测试，而不是把错误现状写进技能。
5. **最小改动、可审计交付**：只暂存本任务文件；不 `git add -A`/`git add .`；
   每次修正后跑文档/技能审计、form 审计与 `git diff --check`，并在任务日志
   记录发现、修正与验证命令。
6. **不要用“未运行”的借口**：纯文档/技能/存根改动不需要 GPU/DCU 作业，但必须
   完成所有静态审计与可运行的 CPU 测试，并在报告写明“未启动作业（作业数 0）”。

## 工作流

### 1. 列范围并建立基线

- 先确认改动范围：所有技能目录、相关 `docs/**`、相关代码注释、ABI 桩/存根与测试；
- 扫描近期的默认值变更、ABI 入口新增、目录重命名（如 `examples/` 迁移）、
  弃用标记（Strict-MG、旧 outer 等），这些最常留下过时引用；
- 记录当前 HEAD、干净工作区和相关审计基线（先跑一遍审计，不要假设它本来通过）。

### 2. 逐类核对事实（用命令而不是印象）

**计数与清单**

```bash
# 目录/文件数量：注意区分实际文件与 AGENTS 等附属文件
ls cpp/cuda/qcu/include/*.h | wc -l
ls cpp/cuda/qcu/src/*.cu | wc -l
wc -l cpp/cuda/qcu/include/lattice_clover_multigrid.h

# C API 名称必须覆盖所有前缀与返回类型，按唯一名字计数而不是出现次数
grep -oE '\b(apply|test|get|verify)[A-Za-z0-9]+Qcu\b' \
  cpp/cuda/qcu/python/pyqcu.h | sort -u | wc -l
# 常见错误：只 grep '^(void|int) '、漏掉返回类型/换行函数签名，或把 qcu.pyx
# 中 cimport + def 的重复出现当成入口数。对 .h/.pxd/.pyx/.pyi 分别计数再比较。

# 导出的动态符号（确认是 T 文本符号并检查名称集合）
nm -D cpp/cuda/qcu/libqcu.so | grep ' T ' | head
nm -D cpp/kupl/qcu/libqcu.so | grep -c ' T '     # KUPL 当前 41

# 成对文件是否真的一致
md5sum pyqcu/cuda/qcu/qcu_api.pxd pyqcu/cuda/qcu/qcu.pxd
diff pyqcu/cuda/qcu/qcu_api.pxd pyqcu/cuda/qcu/qcu.pxd
```

- 表格/列表漏行与数字同样重要：计数对了但缺了新头文件/新 `.cu`/新 API 行，
  仍然是不完整审计；用名称集合做差集，不要只改数字。
- 任何“共 N 个/有 N 行/约 N 行”的硬编码都容易过时；能写集合语义（“覆盖全部
  49 个入口”）时优先写语义，必须写数字时必须同时写核对命令或日期。

**默认值与协议（逐项回源码）**

- 找到真正消费参数/环境变量的代码行，核对：
  - 零值/未设的默认回填（例如 CUDA MG `parse_params()` 把零 mode word 回填为
    FGMRES(10)+MR+post20，并把 `_MG_MU_PRE_` 0 改写为 -1）；
  - 条件分支的完整谓词（例如 `even_pc_ = ... && !solver_single_rank`，不要
    只看 `_even_pc_enabled()` 就断言“单 rank 默认 even-even”）；
  - 环境变量是“存在即生效”还是 `=1` 语义（例如 `getenv(...) == nullptr` 谓词）；
  - rank/精度/几何边界，以及显式环境变量能否覆盖默认。
- 对照四类载体：C++ 头文件/实现、Python wrapper/默认参数、文档/技能、测试与
  报告字段；任意一处不同都要先判断谁是权威，再修其余处。

**版本/生成器/历史结论边界**

- 对算法结论追问三件事：哪个生成器版本？什么配置（dof/mg-grid/nv_iters/
  rank/dtype）？什么日期/提交？
- 典型例子：`build_schur_levels` 的 `nv_iters=2` 调参表属于旧逐列逆迭代
  (`inverse-iteration/2`)，不能外推到 2026-12-16 起原生默认的
  `block-subspace/1`；CUDA `coarse-max-iter 5` 是 2026-12-06 历史结论，当前
  `mg_best` 默认已是 8/1e9。
- 处理方式：保留表格/证据，但在标题、段首或表前加“历史/适用范围/当时配置”，
  并指向当前权威源；不要把历史段删得无法追溯。

**交叉引用与 ABI 不变量**

- 核对 `pyqcu.h` ↔ `qcu_api.pxd` ↔ `qcu.pxd` ↔ `qcu.pyx` ↔ `qcu.pyi` ↔
  ABI 测试与 `cuda_only_names`：
  - `qcu.pxd` 必须与 `qcu_api.pxd` 字节一致；只改一个会让静态测试失败；
  - 新增 C API 时，`qcu.pyi` 每个入口要有参数名一致的 `def`，否则
    `test_qcu_python_interface_audit.py` 会报 `pyi != pyx`；
  - 测试里的硬编码入口计数（如 `assert len(header) == 41`）与注释要一起改；
  - 若发现某辅助脚本覆盖清单也落后（如 `single_qcu_api.py` 的
    `FUNCTION_TO_TEST`），记录为剩余问题，不要谎报它已通过。

### 3. 修正写作规则

- 改 `SKILL.md` 前先数行数：审计硬门是 **< 500 行（最多 499 行，500 即 FAIL）**。
  加内容时同步压缩旧段落、合并列表项或把长细节移到 `references/`；不要靠删掉
  必须保留的不变量来腾行数。
- `AGENTS.md` 必须 ≤12 行、首行精确为 `# AGENTS.md — <目录名>`、正文指向
  `SKILL.md`；只做导航与硬边界，不复制正文。
- `SKILL.md` 首行 frontmatter 的 `name` 必须与目录名逐字符一致；description 写
  “何时触发/覆盖场景”（含“当……时使用”等触发词），≤260 字符，不写实现流水账。
- 所有相对 Markdown 链接、技能根目录附属文件、`references/**` 文件都必须存在并在
  `SKILL.md`/`AGENTS.md` 中声明，否则 `audit-docs-skills.py` 会报
  `POINTER`/断链；不要新增未登记子目录。
- 更新 `skills/AGENTS.md` 技能表：一行且仅一行（正则 `\| \`name\` \|`），并同步
  两处计数（文首“当前 N/N”与 `## 技能表（N/N）`）；`N` 等于实际 `pyqcu-*` 目录数。
  同时更新根 `AGENTS.md` 的 `skills/`（N 个技能目录）说明。只有新增/删除技能目录
  才改技能计数；仅新增 reference 不改计数。
- 修正共享事实（默认值、ABI 数、协议字段、deprecation 标记）时，搜索整个
  `skills/`、兄弟 `AGENTS.md`、根 `AGENTS.md`、相关 `references/` 与 `logs/`
  记录；也要检查命令示例里的旧 flag 和旧输出。

### 4. 验证与交付

```bash
python -B skills/pyqcu-docs/scripts/audit-docs-skills.py   # 必须 PASS
bash skills/pyqcu-form/form-audit.sh                      # 必须 PASS（不新增豁免）
"${CONFIGURE_ROOT:-$HOME/configure}/skills/form/scripts/form-large-files-check.sh" \
  --root "$(git rev-parse --show-toplevel)"               # 必须 PASS
git diff --check                                          # 必须干净
python3 -m py_compile <改动的 .py>                         # 如改动 docstring/脚本
# 若改动 ABI 副本/存根，跑对应静态测试（CPU 即可）
PYTHONPATH="$PWD" ~/quda-build/venv-torch/bin/python -m pytest -q \
  pyqcu/testing/python/test_qcu_python_interface_audit.py
```

- 如果审计报 `SKILL-SIZE`（500 行）就压缩文字并重跑；不要改审计脚本或删检查项。
- 修改 `docs/**`/`skills/**` 之外只是顺带修了 ABI 副本时，在提交说明和任务日志
  分开写清“技能修正”与“载体同步”，方便回溯。
- 日志按 `logs/vYYYYMMDD.txt` 追加章节（记录用户指示、发现、修正、验证命令与
  结果，是否启动作业）；提交按逻辑分组、显式 `git add <paths>`，遵循 tag/推送规则
  （未要求不要推送）。
- 最终报告写清：改了什么/在哪（提交或文件）、验证结果、未解决的遗留项
  （例如仍未更新的辅助脚本清单）；不要把“尚未验证”写成“已完成”。

## 本次审计的典型发现（2026-12-18，供类比）

- 计数链式过时：include 24→28、src 32/34→37、C API 37/41/44→49；根 AGENTS 与
  多个技能/AGENTS 分散持有旧数字，必须全库搜索而不是只改主文件。
- 描述性错误：`lattice_sap.h` 被写成“5-stream MG 平滑器”，实际是未接入生产
  V-cycle 的实验原型；CUDA Clover BiCGStab even-even 只在多 rank 默认，单 rank
  固定 fused symmetric odd-Schur。
- 默认协议变化：`params[54:58]=0` 不再是旧 BiCGStab 周期修正，而是
  FGMRES(10)+MR+post20 与 `_MG_MU_PRE_=-1`；旧路径需显式弃用位。
- 算法边界：transition ≥2 不是“只能 Python 探针”——CUDA 上 `mg_transition`
  默认调 C++ tagged transition builder 与 fused coarse solve，但双门与
  `inverse-iteration/2` identity 仍必须核对。
- 隐藏漂移：`qcu.pxd` 与 `qcu_api.pxd` md5 不同、`qcu.pyi` 缺 8 个入口存根、
  测试仍断言 41 个入口；修完载体后 `test_qcu_python_interface_audit.py` 恢复
  24 passed。
- 编辑副作用：给 499 行的 SKILL 加几行就触发 `SKILL-SIZE`；改完必须重新跑
  `audit-docs-skills.py` 而不是凭上一次 PASS。

## 反模式清单

| 反模式 | 后果 / 正确做法 |
|---|---|
| 凭记忆写“共 41 个入口/5745 行” | 数字很快过时；用命令算并尽量写集合语义或注明日期 |
| 只跑一次 grep 就计数 | 漏换行签名/返回类型/唯一化；分文件数、按 name 集合做差集 |
| 看到“历史最佳配置”直接改名成默认 | 先查当前代码默认值与日期；历史段加时点范围，不删证据 |
| 把“默认/唯一/无法/必须”沿用旧文 | 逐条回源码验证谓词、分支条件与当前实现 |
| 只改 skill 不修源、或只修源不更新 skill | 双源继续漂移；确定权威源后同步并跑测试 |
| 改测试只是让 CI 变绿 | 先确认不变量是什么；修载体（pxd/pyi）再更新断言与注释 |
| 新增 skill 忘了计数 | `audit-docs-skills.py`/`form-audit.sh` 会失败；同步 SKILL/AGENTS/两处计数/根 AGENTS |
| 改完 499 行 SKILL 不检查行数 | 触发 `SKILL-SIZE`；加内容必须等量压缩或移至 references/ |
| 用 `git add -A`、顺手改无关文件 | 污染提交；显式暂存本任务文件并按逻辑拆提交 |
| 报告“已完成”但不列验证与遗留 | 不可复核；列出审计输出、测试数、作业数与未解决项 |
