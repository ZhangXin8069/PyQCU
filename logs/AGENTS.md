# AGENTS.md — logs

`logs/` 只保存当前任务尚未形成 tag 归档的日志、图表和阶段报告。阶段结果先进入
待 tag 提交，tag 创建后再用独立清理提交删除工作区报告副本。

## 生命周期

1. 当前任务把 `.json/.log/.tsv/.txt/.stdout`、阶段报告和图表写入 `logs/**`；
2. 验证完成后提交报告并创建对应 tag；
3. 在后续清理提交中删除报告、图表及其它可由 tag 恢复的阶段产物；
4. 后续读取使用 `git show <tag>:<path>`，不恢复永久副本。

`logs/<tag>/**` 不作为报告的长期存放位置。若报告已经进入 tag，工作区仍存在同名副本
即属于格式冲突；若尚未进入 tag，则必须先提交并打 tag，再执行删除。

## 目录职责

- `logs/data/`：从 `data/**` 提升出的当前运行摘要；
- `logs/clover_multigrid.log`：现役 C++ 求解器收敛输出；
- `data/logs/<tag>/`：tag 关联的数据、张量或 cache 实体；
- `data/logs/nullvec_cache/`：共享 null-vector/粗算子缓存实体；
- 测试与脚本实体位于 `pyqcu/testing/**`，不放入 `logs/`。

## 日志索引

### 2026-10-20-big-file-purge - final - 2026-10-20 00:55:24 +0800
- 主任务: Git 历史大文件永久删除与仓库瘦身
- 日志文件: logs/v2026102000.txt
- 文件大小: 5512 bytes
- 触发原因: 任务完成
- 关键内容: 删除 8 个远程历史大文件路径、重写并强制同步 2 个分支和 275 个标签，完成本地与远端可达历史验证。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
### 2026-10-20-tag-dev96 - final - 2026-10-20 01:01:47 +0800
- 主任务: 创建本地 dev96 附注标签
- 日志文件: logs/v2026102001.txt
- 文件大小: 3442 bytes
- 触发原因: 任务完成
- 关键内容: 基于 dev95 创建本地 dev96，记录 Git 历史瘦身；peeled commit 与 HEAD 一致，标签链自检通过，未推送远程。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
### 2026-10-20-form-agents-final - final - 2026-10-20 01:16:53 +0800
- 主任务: PyQCU 2026-10-20 form 根规则托管块同步与本地技能补强
- 日志文件: logs/v2026102001-2.txt
- 文件大小: 7359 bytes
- 触发原因: 任务完成
- 关键内容: 完成 AGENTS form 唯一标记块同步、本地技能例外边界说明、任务文档与全部指定验证，终态未提交。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
### tag-dev97-20261020 - final - 2026-10-20 01:32:20 +0800
- 主任务: 创建 PyQCU dev97 本地附注标签
- 日志文件: logs/v2026102001-3.txt
- 文件大小: 3261 bytes
- 触发原因: 任务完成
- 关键内容: PyQCU dev97 已创建并与 HEAD 对齐；历史链旧问题保留，标签未推送
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
历史读取示例：

```bash
git show dev73:logs/dev73/review-2026-07-28.md
git show dev94:logs/stab33/report_multigrid_python_20260828.tex
```
## dev98-csw-kupl-final - final - 2026-10-20 05:22:40 +0800
- 主任务: PyQCU Csw、QcuRuntime/simple 与独立 KUPL MPI+OpenMP 后端
- 日志文件: logs/v2026102005.txt
- 文件大小: 8205 bytes
- 触发原因: 任务完成
- 关键内容: Csw/接口/简单示例完成；KUPL 24/37 实现，高级入口 fail closed；验证与外部 QUDA 阻塞如实记录
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## quda-sm70-runtime-align - final - 2026-10-20 09:04:09 +0800
- 主任务: 修复 PyQUDA 加载 sm60 QUDA 导致 V100 no kernel image，并对齐 QCU/QUDA mass normalization
- 日志文件: logs/v2026102009-2.txt
- 文件大小: 5477 bytes
- 触发原因: 任务完成
- 关键内容: sm70 预载、env 选择、kappa normalization 与同源数值比较均修复并验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kupl-qcu-structure - final - 2026-10-20 09:18:07 +0800
- 主任务: KUPL QCU 与 CUDA QCU 结构对齐重构及回归
- 日志文件: logs/v2026102009.txt
- 文件大小: 6743 bytes
- 触发原因: 任务完成
- 关键内容: KUPL QCU 分层重构、LatticeSet 门面、37 项 ABI 门禁与 Release/UBSAN 回归
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kupl-cuda-alignment - final - 2026-10-20 11:51:08 +0800
- 主任务: KUPL QCU 与 CUDA QCU 对齐重构
- 日志文件: logs/v2026102011.txt
- 文件大小: 6565 bytes
- 触发原因: 任务完成
- 关键内容: 37 项 ABI、strict/legacy MG 语义、workspace 账本与回归完成；Release/UBSAN/CTest/pytest/form 全绿。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 01a1574f-context - final - 2026-10-20 14:12:06 +0800
- 主任务: KUPL independent simple tests and performance optimization
- 日志文件: logs/v2026102014.txt
- 文件大小: 6288 bytes
- 触发原因: 任务完成
- 关键内容: KUPL simple/QUDA correctness plus adaptive SIMD and solver/MG optimization
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 20261021-kupl-cuda-multigpu - final - 2026-10-21 00:54:57 +0800
- 主任务: KUPL Kunpeng NUMA 与 CUDA A100 多卡 debug/优化
- 日志文件: logs/v2026102100.txt
- 文件大小: 10499 bytes
- 触发原因: 任务完成
- 关键内容: 修复 KUPL 24 核线程契约、验证双 NUMA，优化 CUDA 纯 MG 路径并完成双 A100 与真实 LIME 回归
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## refer-git-rep - final - 2026-10-21 05:10:19 +0800
- 主任务: 整理 refer/git-rep 参考库结构
- 日志文件: logs/v2026102105.txt
- 文件大小: 5523 bytes
- 触发原因: 任务完成
- 关键内容: 参考库改为上游 submodule，34 份自产报告集中归档，form 审计通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## docs-progress-dev99-1640349d - final - 2026-10-21 06:31:38 +0800
- 主任务: archive-dev99-to-1640349d-summary
- 日志文件: logs/v2026102106.txt
- 文件大小: 2509 bytes
- 触发原因: 任务完成
- 关键内容: 完整进度总结已保存到 docs，并完成文档格式审计
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tag-dev100 - final - 2026-10-21 06:36:52 +0800
- 主任务: create-dev100-local-tag
- 日志文件: logs/v2026102106-2.txt
- 文件大小: 3494 bytes
- 触发原因: 任务完成
- 关键内容: 创建并验证本地附注标签 dev100，未推送远程
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## stage1-production-mg-20261021 - stage - 2026-10-21 09:09:23 +0800
- 主任务: 比照 QUDA 迭代 debug/优化 KUPL QCU 与 CUDA QCU，MG 为主、BiCGStab 为辅
- 日志文件: logs/v202610210909.txt
- 文件大小: 10774 bytes
- 触发原因: 阶段成果
- 关键内容: 完成 CUDA/KUPL MG 生命周期、缓存、停止判据与 Schur fallback 修复；生产 24^3x64 c64 三方基线与 KUPL 1/2/4/8/16 线程扩展通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage2-cuda-d2d-mg-20261021 - stage - 2026-10-21 09:14:13 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610210914.txt
- 文件大小: 5027 bytes
- 触发原因: 阶段成果
- 关键内容: nvprof 定位整向量 D2D 拷贝热点；cudaMemcpyAsync 使 CUDA MG 降 20.6%、BiCGStab 降 26.7%，三方生产口径与回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage3-cuda-mg-rx-20261021 - stage - 2026-10-21 09:52:08 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610210952.txt
- 文件大小: 5553 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA mg_give_rx 合并访存优化；MG 后端降 21.7%，三方性能与回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage4-cuda-lazy-workspace-kupl-lane16-20261021 - stage - 2026-10-21 10:35:20 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211035.txt
- 文件大小: 6495 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA MG lazy workspace 降 19.4%；KUPL Wilson lane16 微基准降 19.5%；三方回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage5-cuda-fused-clover-io-20261021 - stage - 2026-10-21 10:42:36 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211042.txt
- 文件大小: 4913 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA Clover I/O 融合：MG 再降 6.0%，BiCGStab 再降 6.2%，三方回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage6-cuda-clover-subtract-fusion-20261021 - stage - 2026-10-21 10:47:42 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211047.txt
- 文件大小: 4556 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA Clover 减法融合：MG 再降 1.9%，BiCGStab 再降 2.8%，粗修正与残差通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage7-cuda-fused-wilson-clover-20261021 - stage - 2026-10-21 10:59:34 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211059.txt
- 文件大小: 5196 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA c64 Wilson+Clover 融合：MG 再降 4.5%，BiCGStab 再降 0.9%，strict 与粗修正通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage8-kupl-production-mpi-20261021 - stage - 2026-10-21 11:15:56 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211115.txt
- 文件大小: 4635 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL 生产 MPI 分片与强扩展：4x4 y 分解降至 5.439 s，效率 79.9%
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage9-kupl-schur-zero-cache-mpi-20261021 - stage - 2026-10-21 11:17:58 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211117.txt
- 文件大小: 4319 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL restart=0 零 coarse-cache 冷启动；4x4 MPI 中位 5.635 s、RSS 1.13 GB
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage10-final-verified-state-20261021 - stage - 2026-10-21 11:29:35 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU；MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610211129.txt
- 文件大小: 6473 bytes
- 触发原因: 阶段成果
- 关键内容: 最终复核：CUDA MG 0.1720 s、KUPL 4x4 5.649 s、CUDA BiCG 0.1872 s；测试与构建通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## mg-assets-analysis - final - 2026-10-21 17:21:14 +0800
- 主任务: 解释 QCU 完整 33-tensor 粗层资产
- 日志文件: logs/v2026102117.txt
- 文件大小: 6570 bytes
- 触发原因: 任务完成
- 关键内容: 从物理来源、三数组布局、完整缓存边界和 strict cache 区别说明 QCU 33-tensor 粗层资产；CPU 打包与缓存回归通过。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## mg-cache-comparison - final - 2026-10-21 17:32:32 +0800
- 主任务: 对比 33-tensor cache 与 Strict cache
- 日志文件: logs/v2026102117-2.txt
- 文件大小: 8067 bytes
- 触发原因: 任务完成
- 关键内容: 从粗算子数学表示、几何、张量内容、内存、构建、kernel、缓存完整性和运行期 ABI 对比两种 MG cache；33 项 Strict 与 4 项旧 cache 测试通过。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## skills-mg-cache-doc - final - 2026-10-21 18:01:44 +0800
- 主任务: 将 33-tensor cache 与 Strict cache 对比写入 skills
- 日志文件: logs/v2026102118.txt
- 文件大小: 4452 bytes
- 触发原因: 任务完成
- 关键内容: 在 pyqcu-solver 技能新增 MG cache 对比参考、触发入口与索引同步；27 项缓存回归和源码锚点检查通过，form audit 仅命中未修改的既有文档。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## stage12-cuda-nullvec-kupl-onsite-20261021 - stage - 2026-10-21 18:08:39 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅
- 日志文件: logs/v202610211808.txt
- 文件大小: 10179 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA null-vector BiCGStab chunk 6 改善约 29%；KUPL onsite c64 生产 A/B 改善 7.2%，c128 微基准改善约 13.2% 但生产样本不足；完整冷 setup 与三方回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage13-cuda-gather-w8-kupl-tile512-20261021 - stage - 2026-10-21 19:25:37 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅；并行派发 CUDA/KUPL 子 agent
- 日志文件: logs/v202610211925.txt
- 文件大小: 12573 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA stencil gather+W8 使 cold setup 降 46.85%；KUPL coarse tile512 等使 4-rank MG 降 68.18%；三方报告、CTest 29/29 与 strict tier1 全绿
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage16-paired-reduction-20261021 - stage - 2026-10-21 21:07:57 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅；并行执行 CUDA/KUPL 子 agent
- 日志文件: logs/v202610212107.txt
- 文件大小: 11229 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA Clover BiCG 成对归约 2.18%，KUPL 4-rank legacy MG 成对归约 4.19%；CUDA MG 无 V-cycle 回归，三方报告与门禁通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage17-clover-block-gate-20261021 - stage - 2026-10-21 21:29:43 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅
- 日志文件: logs/v202610212129.txt
- 文件大小: 7685 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA legacy MG 增加严格 Clover 6x6 结构检测与完整 12x12 回退；生产 MG 后端降低 16.04%，解逐元素相同，三方报告与门禁通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage18-bicg-clover-block-20261021 - stage - 2026-10-21 21:39:33 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅
- 日志文件: logs/v202610212139.txt
- 文件大小: 6132 bytes
- 触发原因: 阶段成果
- 关键内容: Clover BiCGStab 6x6 结构门控降低 16.58% 并逐元素保持解；CUDA wall 比 QUDA 快 3.59%，三方报告与 strict 门禁通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage19-fused-norm-rejected-20261021 - stage - 2026-10-21 21:51:46 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主、BiCGStab 为辅
- 日志文件: logs/v202610212151.txt
- 文件大小: 5533 bytes
- 触发原因: 阶段成果
- 关键内容: 融合 r/x 与残差范数候选仅 0.23% 收益已撤销；最终 CUDA BiCG wall 比 QUDA 快 4.91%，三方报告与门禁通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage20-sync-chunk-kupl-scaling-20261021 - stage - 2026-10-21 22:20:17 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610212220.txt
- 文件大小: 10416 bytes
- 触发原因: 阶段成果
- 关键内容: Stage20 CUDA 每2迭代收敛检查降低1.80%，CUDA 18对QUDA 19次且wall快6.33%；KUPL c64 4-rank 2.978x/74.5%，c128生产restart0与独立BiCG真残差通过；严格标注MG不可比口径与c128 coarse V-cycle缺口
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage21-mg-pair-reduction-20261021 - stage - 2026-10-21 23:43:50 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610212343.txt
- 文件大小: 7368 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA legacy MG fine成对归约ABBA降低3.01%，20 iterations与生产真残差门禁保持；strict/c64/c128/ABI全绿；Graph与双流overlap候选实测失败已撤销，并完成三方性能报告
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage22-mg-single-dot-20261021 - stage - 2026-10-21 23:55:52 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主，BiCGStab 为辅；CUDA/KUPL 子任务并行
- 日志文件: logs/v202610212355.txt
- 文件大小: 6719 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA legacy MG fine单点积ABBA再降3.38%，相对Stage20累计降5.88%；strict/Clover/ABI/c64/c128全绿；KUPL专项并行调查2/4-rank效率损失并报告三方性能
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage23-parallel-diagnostics-20261022 - stage - 2026-10-22 00:21:56 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主，BiCGStab 为辅；CUDA/KUPL 并行诊断
- 日志文件: logs/v202610220021.txt
- 文件大小: 6903 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL瓶颈分解显示4-rank fine apply占73.2%，5→4 Allreduce候选慢10.67%已撤销；CUDA 6x6特化仅0.19%且无寄存器收益已撤销；两侧门禁通过并给出三方性能
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage24-real-mg-and-kupl-fine-20261022 - stage - 2026-10-22 00:44:28 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：真实 MG、fine dslash 与并行效率
- 日志文件: logs/v202610220044.txt
- 文件大小: 7144 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA E12真实MG各模式均慢于fine-only，deflate残差更低但wall增9.9%；KUPL fine标量边界SIMD候选慢4.60%已撤销；完成三方性能与容量约束报告
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stage25-bicg-single-dot-20261022 - stage - 2026-10-22 01:04:50 +0800
- 主任务: 持续比照 QUDA 优化 KUPL/CUDA QCU：MG 为主，BiCGStab 为辅
- 日志文件: logs/v202610220104.txt
- 文件大小: 5936 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA standalone Clover BiCG单点积ABBA降低2.85%，18 iterations与真残差保持，相对QUDA wall快10.11%；冷构建null-space无显著变化；完成三方报告和完整门禁
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## dev100-to-worktree-handoff-20261022 - general - 2026-10-22 01:10:47 +0800
- 主任务: dev100 至当前工作区工作总结与续接交接
- 日志文件: logs/v20261022011047.txt
- 文件大小: 6083 bytes
- 触发原因: 一般记录
- 关键内容: 新增dev100至今Markdown总结并生成续接TXT：当前CUDA BiCG 0.120462s、MG 0.13295s，KUPL 4-rank 15.072466s；记录保留优化、撤销方向、门禁证据、风险与下一阶段优先级
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tag-dev101-20261022 - final - 2026-10-22 01:16:58 +0800
- 主任务: PyQCU dev101 本地开发标签归档
- 日志文件: logs/v2026102201.txt
- 文件大小: 3852 bytes
- 触发原因: 任务完成
- 关键内容: 创建 dev101 注释标签，固定 HEAD 5a21a5e6，验证本地标签链；未提交工作区和未推送状态明确保留
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## form-20261022 - final - 2026-10-22 01:37:19 +0800
- 主任务: PyQCU form 整理：tag 名路径整改与目录索引补齐
- 日志文件: logs/v2026102201-2.txt
- 文件大小: 7243 bytes
- 触发原因: 任务完成
- 关键内容: 重命名 2 组 tag 名路径资产、补齐 refer/docs 索引与 form 例外口径；审计 PASS，豁免 1069 项，tag-chain 回归与 bash -n 通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## three-way-benchmark-20261022 - final - 2026-10-22 03:17:11 +0800
- 主任务: CUDA QCU / KUPL QCU / QUDA 三方性能测评与一键脚本
- 日志文件: logs/v2026102203.txt
- 文件大小: 8085 bytes
- 触发原因: 任务完成
- 关键内容: CUDA BiCG 比 QUDA 快13.20%；KUPL restart=0 快2.8-3倍、L24 4-rank 5.530s；报告与bench_three_way.py交付，门禁PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## three-way-benchmark-20261022 - final - 2026-10-22 06:11:42 +0800
- 主任务: CUDA QCU / KUPL QCU / QUDA 三方性能测评、生产脚本拆分与多 rank 真残差
- 日志文件: logs/v2026102206.txt
- 文件大小: 14547 bytes
- 触发原因: 任务完成
- 关键内容: 生产/测量脚本拆分、分布式独立真残差、sm60/sm70、同窗三方测量、并行扩展与 LTO 优化
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## simple-mpi - final - 2026-10-22 15:35:49 +0800
- 主任务: 实现 pyqcu/testing/simple MPI 小格点入口
- 日志文件: logs/v2026102215.txt
- 文件大小: 7764 bytes
- 触发原因: 任务完成
- 关键内容: 新增 KUPL/CUDA MPI 小格点 QCU MG 入口，LIME 兼容并完成两后端 PASS 验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## simple-docs - final - 2026-10-22 16:13:12 +0800
- 主任务: 丰富 simple 与 simple/mpi 用户文档并补充 OpenMPI 绑定说明
- 日志文件: logs/v2026102216.txt
- 文件大小: 7482 bytes
- 触发原因: 任务完成
- 关键内容: 重写两目录用户文档，覆盖全部主要 CLI、LIME、报告和 OpenMPI 绑定，并完成实现一致性修复与验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test9-dev103-profiler-summary - final - 2026-10-22 16:29:26 +0800
- 主任务: 汇总 test9 至 dev103 标签区间的 QCU/PyQCU/QUDA 求解器性能记录
- 日志文件: logs/v2026102216-2.txt
- 文件大小: 89489 bytes
- 触发原因: 任务完成
- 关键内容: 340 个唯一性能/失败/备注记录；test27 66 行与 stab48 57 行完整入表；仅汇总不重测
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-quda-mg-docs - final - 2026-10-22 16:41:15 +0800
- 主任务: 编写 QCU 与 QUDA MultiGrid 算法组成和流程图文档
- 日志文件: logs/v2026102216-3.txt
- 文件大小: 5345 bytes
- 触发原因: 任务完成
- 关键内容: 新增 docs/qcu_quda_multigrid_algorithms.md，含 7 张 Mermaid 流程图、默认参数快照和并排对照
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-quda-mg-subalgorithm-docs - final - 2026-10-22 16:55:53 +0800
- 主任务: 展开 QCU/QUDA MG 子算法分析、流程图和同类算法优劣
- 日志文件: logs/v2026102216-4.txt
- 文件大小: 5220 bytes
- 触发原因: 任务完成
- 关键内容: 新增 1354 行子算法详解，含 25 张 Mermaid 流程图、52 个 LaTeX 公式块和同类算法权衡
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test9-dev103-profiler-summary - final - 2026-10-22 17:04:48 +0800
- 主任务: 为 test9 至 dev103 求解器性能汇总补充统一环境信息
- 日志文件: logs/v2026102217.txt
- 文件大小: 103782 bytes
- 触发原因: 任务完成
- 关键内容: 30 张记录表统一环境列；409 个唯一记录 ID、13 个环境定义；X99 未确认项明确保留；仅汇总不重测
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## analysis - final - 2026-10-22 17:05:37 +0800
- 主任务: QCU MG 粗层 gauge/clover 与 dslash 表示
- 日志文件: logs/v2026102217-2.txt
- 文件大小: 5207 bytes
- 触发原因: 任务完成
- 关键内容: 区分 legacy 33-tensor Schur/Galerkin 粗算子与 Strict/QUDA X-Y-Yhat 表示
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## docs - final - 2026-10-22 17:11:14 +0800
- 主任务: 将 QCU/QUDA MG 粗层 dslash 表示调查写入 docs
- 日志文件: logs/v2026102217-3.txt
- 文件大小: 3605 bytes
- 触发原因: 任务完成
- 关键内容: 新增粗层算子表示正式文档，更新索引与算法总览交叉引用，并完成 Markdown 与仓库检查
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## analysis - final - 2026-10-22 17:17:41 +0800
- 主任务: 核查 C++ QCU 与 Torch/PyQCU 当前默认 MG 路径
- 日志文件: logs/v2026102217-4.txt
- 文件大小: 3794 bytes
- 触发原因: 任务完成
- 关键内容: 确认 C++ 与 Torch 均并存 Legacy/Strict，但现有 MG 驱动和构造默认均为 Legacy/非 Strict，Strict 需显式选择
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## analysis - final - 2026-10-22 17:24:42 +0800
- 主任务: 解释 C++ QCU 默认 Legacy MG 而非 Strict-MG 的原因
- 日志文件: logs/v2026102217-5.txt
- 文件大小: 4614 bytes
- 触发原因: 任务完成
- 关键内容: 默认由调用兼容性和工程边界决定，并非统一性能裁决；Strict 的 setup/cache 成本需按重复求解场景摊销
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## analysis - final - 2026-10-22 17:31:25 +0800
- 主任务: 比较 C++ QCU Legacy 与 Strict 的完成度和多卡能力
- 日志文件: logs/v2026102217-6.txt
- 文件大小: 4161 bytes
- 触发原因: 任务完成
- 关键内容: 综合完成度 Legacy 最高；CUDA Legacy/Strict 均支持 MPI 一进程一卡多卡，Legacy 另有单进程多线程多 GPU 驱动
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## analysis - final - 2026-10-22 17:38:57 +0800
- 主任务: 解释 Legacy 单进程多线程多 GPU 驱动
- 日志文件: logs/v2026102217-7.txt
- 文件大小: 3114 bytes
- 触发原因: 任务完成
- 关键内容: MultiGpuMultigrid 是一个进程内每线程绑定一张 GPU 并独立执行完整 MG，属于复制式吞吐并行而非单次 solve 的跨卡分域
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## docs - final - 2026-10-22 17:55:58 +0800
- 主任务: 标注 MultiGpuMultigrid 为测试专用并固化 CUDA 进程-rank-设备拓扑
- 日志文件: logs/v2026102217-8.txt
- 文件大小: 4439 bytes
- 触发原因: 任务完成
- 关键内容: 同步代码注释、AGENTS、skills 与用户文档，明确显式 opt-in 和一句进程-rank-设备生产约定
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## skills - final - 2026-10-22 18:03:49 +0800
- 主任务: 将 CUDA 进程-rank-设备与 MultiGpu 测试专用约定写入 skills
- 日志文件: logs/v2026102218.txt
- 文件大小: 4256 bytes
- 触发原因: 任务完成
- 关键内容: 在 skills 根约定和 15 个相关 skill 中建立一进程一 rank 一设备规则，并同步 AGENTS 与当前 Strict MPI 能力
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## docs-to-skills - final - 2026-10-22 18:36:52 +0800
- 主任务: 提取 docs 参考内容到 skills
- 日志文件: logs/v2026102218-2.txt
- 文件大小: 4469 bytes
- 触发原因: 任务完成
- 关键内容: 新增 pyqcu-docs 文档导航技能、17/17 来源映射与蒸馏工程参考，并同步域技能指针和文档索引
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## go-on-legacy-vs-strict-20261022 - final - 2026-10-22 23:41:36 +0800
- 主任务: 恢复四个中断运行并完成 MG 弃用审计与状态报告
- 日志文件: logs/v2026102223.txt
- 文件大小: 6559 bytes
- 触发原因: 任务完成
- 关键内容: Legacy/Strict CUDA 报告完成；三条只读审计完成；stable HEAD 9e678901；无 GPU/MPI
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## docs-multigrid-audit-20261022 - final - 2026-10-22 23:46:36 +0800
- 主任务: 将 MultiGrid 审计与 benchmark 状态结果正式写入 docs
- 日志文件: logs/v2026102223-2.txt
- 文件大小: 3908 bytes
- 触发原因: 任务完成
- 关键内容: 新增审计文档；更新 docs 索引和来源映射；状态报告交叉引用；Markdown/form/Git 检查通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## multigrid-unified-wrapper-20261022 - final - 2026-10-22 23:55:26 +0800
- 主任务: 重构 PyQCU Torch/CUDA/KUPL multigrid 层级与统一接口，并归档 strict/legacy 对比摘要
- 日志文件: logs/v2026102223-3.txt
- 文件大小: 7320 bytes
- 触发原因: 任务完成
- 关键内容: 统一 Multigrid 上层与 StrictMultigrid/LegacyMultigrid 下级；清除 qcu 代码中的 Quda* 命名；CPU/KUPL/V100 回归通过；docs 报告完成
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## legacy-strict-mg-memory-20261023 - final - 2026-10-23 00:09:43 +0800
- 主任务: 比较 QCU Legacy-MG 与 Strict-MG 运行时显存峰值
- 日志文件: logs/v2026102300.txt
- 文件大小: 4437 bytes
- 触发原因: 任务完成
- 关键内容: Legacy-MG 在现有 c64 两级可比记录中峰值更低；Strict 高 32.46% 至 63.25%
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## torch-backend-layout-20261023 - final - 2026-10-23 00:28:34 +0800
- 主任务: 建立 pyqcu/torch 后端命名空间并迁移 Torch 版 qcu 实现，保留公共层与兼容门面
- 日志文件: logs/v2026102300-2.txt
- 文件大小: 5977 bytes
- 触发原因: 任务完成
- 关键内容: Torch dslash/solver/smear/tools 已迁移到 pyqcu/torch；公共 lattice/tools/selector 保留顶层；CPU/KUPL/V100 回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## docs-conclusions-to-skills-20261023 - final - 2026-10-23 00:31:08 +0800
- 主任务: 将 Legacy/Strict-MG 显存结论写入 docs，并将全部 docs 的稳定结论同步到 skills
- 日志文件: logs/v2026102300-3.txt
- 文件大小: 6065 bytes
- 触发原因: 任务完成
- 关键内容: 新增显存正式文档；22 份 docs 全部进入技能映射与结论覆盖索引；关键版本、测试和启停边界已校正
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-unified-mg-20261023 - final - 2026-10-23 00:50:10 +0800
- 主任务: 分析 Torch/CUDA/KUPL 的 Legacy 与 Strict MG 并设计统一 PyQCU 接口
- 日志文件: logs/v2026102300-4.txt
- 文件大小: 8674 bytes
- 触发原因: 任务完成
- 关键内容: 完成六实现对比、统一架构设计、Torch Legacy 层级构建回归修复与验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcu-api-p0-20261023 - final - 2026-10-23 01:01:13 +0800
- 主任务: 实现 PyQCU 统一 QCU 架构 P0 公共 API 契约
- 日志文件: logs/v2026102301.txt
- 文件大小: 6355 bytes
- 触发原因: 任务完成
- 关键内容: 新增 pyqcu.api 公共模型、配置、结果、能力、资产清单与 Protocol，并为 Multigrid 增加兼容 solve_result 和最终回归
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## docs-skills-governance-20261023 - final - 2026-10-23 01:14:46 +0800
- 主任务: 全面规范优化 docs 与 skills 目录
- 日志文件: logs/v2026102301-2.txt
- 文件大小: 6494 bytes
- 触发原因: 任务完成
- 关键内容: docs=24、skills=35；建立统一审计器、trigger-only descriptions、唯一 Primary 映射与 pyqcu-api 技能
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## qcu-six-way-benchmark-20261023 - final-uncommitted - 2026-10-23 02:12:41 +0800
- 主任务: 真实 LIME 前缀上的 Torch/CUDA/KUPL 六版本与 QUDA 同配置性能评定
- 日志目录: logs/qcu_six_way_20261023/formal-release
- 摘要文件: summary.json、summary.csv、summary.md、inputs.json、environment.json
- 关键内容: 7 条主路径与 CUDA Legacy fine-only 消融全部 PASS；记录独立真残差、coarse/V-cycle 证据、setup/cache/first workspace/steady 和设备峰值
- 验证: 5 次 steady、同 gauge/source hash、同 c64/tol/max_iter/levels/block/nvec、JSON/CSV 一致性
- 批次状态: uncommitted
## qcu-p1-testing-benchmark-20261023 - final - 2026-10-23 02:31:21 +0800
- 主任务: 统一 QCU P1 接口、整改 testing、拆分 simple、近真实组态六版本性能评定并约定 Legacy-MultiGrid 默认
- 日志文件: logs/v2026102302.txt
- 文件大小: 8997 bytes
- 触发原因: 任务完成
- 关键内容: 完成 LinearOperator/Krylov 统一适配、Legacy 默认约定、注释与测试目录整改、弃用清理、simple 分层和七路径真实 LIME 基准
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-l24-mg-cache - final - 2026-10-23 02:51:56 +0800
- 主任务: QCU L24 Legacy/Strict/QUDA MG cache 口径与大小
- 日志文件: logs/v2026102302-2.txt
- 文件大小: 4973 bytes
- 触发原因: 任务完成
- 关键内容: 按 c64、两级、block2^4、nvec12 核对 Legacy 实际 cache、Strict schema 逻辑尺寸及 QUDA 无持久粗算子 cache
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-l24-mg-cache-formula - final - 2026-10-23 02:56:39 +0800
- 主任务: 推导 L24 QCU Legacy/Strict 与 QUDA MG cache 算式
- 日志文件: logs/v2026102302-3.txt
- 文件大小: 5509 bytes
- 触发原因: 任务完成
- 关键内容: 按 V/Vc/Vodd/P/complex64 展开 Legacy 33-tensor、Strict V/Yhat/X 和 QUDA null-vector 字节公式
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## docs-qcu-l24-mg-cache - final - 2026-10-23 03:15:13 +0800
- 主任务: 保存 L24 MG cache 尺寸计算过程到 docs
- 日志文件: logs/v2026102303.txt
- 文件大小: 3480 bytes
- 触发原因: 任务完成
- 关键内容: 新增正式技术参考文档并同步 pyqcu-docs 索引、映射与提取摘要
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tag-history-query - final - 2026-10-23 09:44:04 +0800
- 主任务: 核查 git tag test27 系列中 QCU 使用 Legacy-MG 还是 Strict-MG
- 日志文件: logs/v2026102309.txt
- 文件大小: 4223 bytes
- 触发原因: 任务完成
- 关键内容: 确认 test27/test27_1/test27_2/test27_3/test27_4 系列使用 pyqcu.cuda.qcu.applyMultigridStrictFgmresQcu，即 Strict-MG；未使用 Legacy-MG。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-multigrid-l32-20261023 - final - 2026-10-23 12:05:13 +0800
- 主任务: PyQCU QCU MultiGrid refactor, unified interfaces, L32 validation and stab closure
- 日志文件: logs/v2026102312.txt
- 文件大小: 6519 bytes
- 触发原因: 任务完成
- 关键内容: L32 Legacy/Strict benchmark closure with full residual gates, comparator skips and final audits
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-multigrid-stab62_1-20261023 - stage - 2026-10-23 22:06:53 +0800
- 主任务: Archive MultiGrid lessons into skills and key execution log
- 日志文件: logs/v202610232206.txt
- 文件大小: 4817 bytes
- 触发原因: 阶段成果
- 关键内容: Skill consolidation for cache layout, capacity teardown, Strict preflight, ABI and log evidence
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 20261027 - final - 2026-10-27 03:00:14 +0800
- 主任务: KUPL 鲲鹏优化与 CUDA test27 对照
- 日志文件: logs/v2026102703.txt
- 文件大小: 7494 bytes
- 触发原因: 任务完成
- 关键内容: KUPL NUMA/内存/cache/归约优化与测试文档完成；CUDA 新同窗实测受 WSL runtime 阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 20261027 - final - 2026-10-27 03:22:28 +0800
- 主任务: KUPL 鲲鹏优化与 CUDA test27 对照（最终复核）
- 日志文件: logs/v2026102703-2.txt
- 文件大小: 5212 bytes
- 触发原因: 任务完成
- 关键内容: KUPL 优化、33x4 CTest、38/50 pytest、初始化/归约实测完成；CUDA 新同窗 runtime blocked
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kupl-kunpeng-continue-20261027 - final - 2026-10-27 08:22:40 +0800
- 主任务: KUPL 鲲鹏 CPU 后端持续优化、真实性能复验、运行时兼容与用户指南收敛
- 日志文件: logs/v2026102708.txt
- 文件大小: 10609 bytes
- 触发原因: 任务完成
- 关键内容: 完成 KUPL Clover tile/原位求逆/惰性 scratch/halo 裁剪、严格鲲鹏 profile 与 MPI prebind；34/34 多构建 CTest、457 pytest 通过，CUDA 新同窗实测受 runtime OOM 阻塞。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## install-dcu-build-fix-20261027 - final - 2026-10-27 16:22:20 +0800
- 主任务: 修复 PyQCU DCU/CUDA 构建失败
- 日志文件: logs/v2026102716.txt
- 文件大小: 6063 bytes
- 触发原因: 任务完成
- 关键内容: 恢复 build.sh 入口，兼容 DTK nvcc 包装器，完成 native/Cython 构建与扩展导入验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dcu-qcu-quda-20261027 - final - 2026-10-27 20:49:38 +0800
- 主任务: PyQCU CUDA-QCU/QUDA MultiGrid comparison and C++ null-vector/stencil setup migration
- 日志文件: logs/v2026102720.txt
- 文件大小: 6148 bytes
- 触发原因: 任务完成
- 关键内容: C++ CGS2 complete for CUDA/KUPL; CUDA MG 1/2/4 cache-hit PASS; null/stencil C++ migration and QUDA comparison remain blocked/partial
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## setup-migration - stage - 2026-10-28 01:56:37 +0800
- 主任务: CUDA QCU/QUDA multigrid comparison and C++ setup migration
- 日志文件: logs/v202610280156.txt
- 文件大小: 4726 bytes
- 触发原因: 阶段成果
- 关键内容: C++ builder, bt=1/sign fixes and CPU verification complete; DCU smoke pending
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 24x24x24x64 full MG cache build - general - 2026-10-28 06:58:52 +0800
- 主任务: CUDA QCU vs QUDA multigrid 1/2/4-rank DCU comparison
- 日志文件: logs/v20261028065852.txt
- 文件大小: 2157 bytes
- 触发原因: 一般记录
- 关键内容: Job 125973519 failed closed on Galerkin error 2.423e-01; no cache/report published
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## 24x24x24x64 cache gate - stage - 2026-10-28 07:15:59 +0800
- 主任务: CUDA QCU vs QUDA multigrid 1/2/4-rank DCU comparison
- 日志文件: logs/v202610280715.txt
- 文件大小: 3439 bytes
- 触发原因: 阶段成果
- 关键内容: Real-gauge CUDA C++ MG cache passed Gram and Galerkin gates; QUDA smoke is next
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## QUDA distributed runtime and pairing - stage - 2026-10-28 08:37:31 +0800
- 主任务: CUDA QCU vs QUDA multigrid 1/2/4-rank DCU comparison
- 日志文件: logs/v202610280837.txt
- 文件大小: 3734 bytes
- 触发原因: 阶段成果
- 关键内容: QUDA HIP runtime repaired; 2/4-rank full-lattice MG PASS; independent residual work continues
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## dcu-qcu-quda-20261027 - stage - 2026-10-28 10:35:09 +0800
- 主任务: CUDA QCU vs QUDA multigrid 1/2/4-rank DCU comparison and MPI optimization
- 日志文件: logs/v202610281035.txt
- 文件大小: 5499 bytes
- 触发原因: 阶段成果
- 关键内容: 24^3x64 cache and 1/2/4-rank runs pass internally; 2-rank QCU optimization improves 24.98%, while 1/4-rank regress; independent NumPy true-residual gate remains FAIL.
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## dcu-qcu-quda-20261027 - final - 2026-10-28 12:07:00 +0800
- 主任务: CUDA QCU vs QUDA multigrid 1/2/4-rank single-node DCU comparison
- 日志文件: logs/v2026102812.txt
- 文件大小: 10884 bytes
- 触发原因: 任务完成
- 关键内容: Completed audited 1/2/4-rank comparison with external residuals, solution cross-check, MPI optimization ABBA, guarded long-run audits, final JSON and Markdown report.
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## install-cmake-constexpr - final - 2026-10-28 19:45:06 +0800
- 主任务: 执行 PyQCU bash install.sh 并修复 CUDA 构建失败
- 日志文件: logs/v2026102819.txt
- 文件大小: 4529 bytes
- 触发原因: 任务完成
- 关键内容: install.sh 全量构建成功，Cython 扩展可导入，新增 CUDA relaxed constexpr 编译选项
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-mg-callchain - final - 2026-10-28 20:27:06 +0800
- 主任务: 简报各版本 qcu 调用 MG 的文件调用链
- 日志文件: logs/v2026102820.txt
- 文件大小: 12163 bytes
- 触发原因: 任务完成
- 关键内容: 静态梳理 TL/TS/CL/CS/KL/KS 六条 MG 调用链
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu_quick_20261028 - stage - 2026-10-28 20:48:33 +0800
- 主任务: cuda版qcu快速性能实测（环境阻塞）
- 日志文件: logs/v202610282048.txt
- 文件大小: 8260 bytes
- 触发原因: 阶段成果
- 关键内容: V100/WSL2 上 cuDevicePrimaryCtxRetain 对三块 GPU 均返回 OUT_OF_MEMORY，CUDA 上下文无法创建，基准无法运行；已定位为驱动/WSL GPU-PV 层故障，非仓库代码或显存峰值问题。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_backend_sync_20261028 - general - 2026-10-28 23:39:03 +0800
- 主任务: PyQCU CUDA/KUPL/Torch 三后端同步优化与 QUDA 性能对比
- 日志文件: logs/v20261028233903.txt
- 文件大小: 5651 bytes
- 触发原因: 一般记录
- 关键内容: 归集本任务全部用户指令、资源约束、MultiGrid 路线和参数调优要求
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_backend_sync_20261028 - stage - 2026-10-29 02:52:54 +0800
- 主任务: PyQCU CUDA/KUPL/Torch 三后端同步优化与 QUDA 性能对比
- 日志文件: logs/v202610290252.txt
- 文件大小: 5225 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA A/B 构建、矩阵公平门、Torch MPI 死锁及 KUPL 鲲鹏潜力审计阶段完成；DCU 作业待调度
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_backend_sync_20261028 - general - 2026-10-29 03:47:33 +0800
- 主任务: PyQCU CUDA/KUPL/Torch 三后端同步优化与 QUDA 性能对比
- 日志文件: logs/v20261029034734.txt
- 文件大小: 947 bytes
- 触发原因: 一般记录
- 关键内容: 一句话归集本任务全部用户可见指令与最新优先级
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_backend_sync_20261028 - general - 2026-10-29 03:52:53 +0800
- 主任务: PyQCU 上个 tag 至当前用户输入指令归集
- 日志文件: logs/v20261029035254.txt
- 文件大小: 1175 bytes
- 触发原因: 一般记录
- 关键内容: 以一句话归集 bug45 之后与项目执行直接相关的全部用户指令
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_backend_sync_20261028 - general - 2026-10-29 04:02:39 +0800
- 主任务: PyQCU CUDA/KUPL/Torch 三后端同步优化与 QUDA 性能对比
- 日志文件: logs/v20261029040239.txt
- 文件大小: 1970 bytes
- 触发原因: 一般记录
- 关键内容: 终止全部待运行对比作业和遗留扫描进程，暂停远程推送及打标
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## Strict-MG 进度简报 - stage - 2026-10-29 06:50:31 +0800
- 主任务: PyQCU CUDA/KUPL/Torch MultiGrid 性能优化与 QUDA 对照
- 日志文件: logs/v202610290650.txt
- 文件大小: 4384 bytes
- 触发原因: 阶段成果
- 关键内容: Strict smoke 已通过残差门但非正式性能；CUDA Legacy 消融无稳定组合收益；字体修复验证通过。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu_unified_8x8x8x16_20261029 - stage - 2026-10-29 09:17:15 +0800
- 主任务: PyQCU unified correctness lattice and MG performance dispatch
- 日志文件: logs/v202610290917.txt
- 文件大小: 5060 bytes
- 触发原因: 阶段成果
- 关键内容: 8x8x8x16 correctness gate; CUDA Legacy/Strict and QUDA MG 1/2/4-rank evidence; validation and skill updates
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## qcu-mg-l32-strict-l48-20261029 - stage - 2026-10-29 10:16:18 +0800
- 主任务: PyQCU MultiGrid L32 Strict 性能、L48 资源门与跨后端 cache/接口统一
- 日志文件: logs/v202610291016.txt
- 文件大小: 8508 bytes
- 触发原因: 阶段成果
- 关键内容: L32 Strict 2/4-rank PASS；L48 builder 因 CPU stencil 空占 GPU 在 5m36s 取消；统一接口/cache 与回归完成
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## test30 - final - 2026-10-29 11:41:04 +0800
- 主任务: PyQCU multi-backend MG cache and L48 resource audit
- 日志文件: logs/v2026102911.txt
- 文件大小: 5439 bytes
- 触发原因: 任务完成
- 关键内容: L8 CUDA GPU builder and KUPL direct cache reuse pass; L48 blocked by 54,976 MiB cgroup OOM; tests and docs synchronized
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test32 - stage - 2026-10-29 13:09:19 +0800
- 主任务: PyQCU L48 Legacy-MG cache and solve
- 日志文件: logs/v202610291309.txt
- 文件大小: 3086 bytes
- 触发原因: 阶段成果
- 关键内容: L48 cache and 4-rank Legacy-MG pass; independent residual remains cgroup-limited; L8 streaming residual validated
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pure-kupl-kunpeng-20261029 - final - 2026-10-29 23:49:54 +0800
- 主任务: 纯 KUPL Kunpeng 安装与旧版 PyTorch 兼容
- 日志文件: logs/v2026102923.txt
- 文件大小: 5149 bytes
- 触发原因: 任务完成
- 关键内容: 新增纯 KUPL 构建入口和旧 Torch dtype 兼容，补齐测试与端到端文档
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dcu-build-and-kupl-make-20261030 - final - 2026-10-30 00:13:29 +0800
- 主任务: 增加 DCU 构建选择与 KUPL make.sh
- 日志文件: logs/v2026103000.txt
- 文件大小: 4339 bytes
- 触发原因: 任务完成
- 关键内容: 新增 install.sh dcu、DTK 编译器预检契约和 cpp/kupl/qcu/make.sh
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tilelang-optional-20261030 - final - 2026-10-30 00:23:59 +0800
- 主任务: 无 TileLang 环境 warning 后 skip
- 日志文件: logs/v2026103000-2.txt
- 文件大小: 3821 bytes
- 触发原因: 任务完成
- 关键内容: 统一 TileLang 单次 warning、CPU fallback 和 NPU/DCU 测试 skip 行为
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test34-continuation-build-dispatch - general - 2026-10-29 22:43:12 +0800
- 主任务: git-tag-test34 QCU/QUDA L24 L32 L48 新构建与新 cache 测试
- 日志文件: logs/v20261029224312.txt
- 文件大小: 2497 bytes
- 触发原因: 一般记录
- 关键内容: QCU rebuilt; setup.py/Python/QUDA runtime issues recorded; three test shards dispatched
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## test34-resume-final-20261029 - final - 2026-10-29 23:51:44 +0800
- 主任务: resume run 20261029T220155.nYVrWC; test34 L24/L32/L48; 50GB disk cleanup
- 日志文件: logs/v2026102923.txt
- 文件大小: 4722 bytes
- 触发原因: 任务完成
- 关键内容: L24 cache/QCU PASS, L24 QUDA blocked-runtime, L32 blocked-cache/timeout, L48 blocked-by-user; reclaimed about 6.2GB
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test34-cuda-qcu-stage-20261030 - stage - 2026-10-30 01:35:13 +0800
- 主任务: resume run 20261029T220155.nYVrWC; CUDA QCU MG formal sampling; L32 cache recovery; 50GB disk cleanup
- 日志文件: logs/v202610300135.txt
- 文件大小: 5032 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA QCU L24 formal 1/2/4-rank PASS; warmup/repeat fixed; L32 remains blocked-cache; 10.9GB core dumps cleaned
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test34-cuda-qcu-hardware-20261030 - stage - 2026-10-30 02:19:46 +0800
- 主任务: resume 20261029T220155.nYVrWC: CUDA QCU L24/L32 MG 与 DCU 硬件报告
- 日志文件: logs/v202610300219.txt
- 文件大小: 4308 bytes
- 触发原因: 阶段成果
- 关键内容: L24 PASS; L32 16-rank timeout, 32-rank recovery running; DCU hardware added to reports; disk 40G/50G
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test34-cuda-qcu-hardware-20261030 - general - 2026-10-30 02:24:17 +0800
- 主任务: 终止 Slurm 作业 126271962 并同步 L32 状态
- 日志文件: logs/v20261030022417.txt
- 文件大小: 1866 bytes
- 触发原因: 一般记录
- 关键内容: User-requested cancellation of L32 32-rank cache job; reports synchronized; partial and audit evidence retained
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## test34-cuda-qcu-final-20261030 - final - 2026-10-30 02:48:36 +0800
- 主任务: test34 CUDA QCU MG、L32 cache恢复、DCU硬件与50GB资源收尾
- 日志文件: logs/v2026103002.txt
- 文件大小: 30325 bytes
- 触发原因: 任务完成
- 关键内容: L24 CUDA QCU MG PASS; L32 BLOCKED-CACHE and stopped by user; QUDA BLOCKED-RUNTIME; L48 BLOCKED-BY-USER; DCU hardware and full report archived; no active jobs; disk 40G/50G
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## AGENTS 规则补齐 - final - 2026-10-30 21:11:35 +0800
- 主任务: 为 cpp/kupl 生成容器级 AGENTS.md
- 日志文件: logs/v2026103021.txt
- 文件大小: 4941 bytes
- 触发原因: 任务完成
- 关键内容: 新增 KUPL 容器规则，明确目录职责、ABI/布局/MPI-OpenMP/NUMA 边界、构建验证和文档权威入口。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## configure-init-dev107-20261031 - final - 2026-10-31 23:27:32 +0800
- 主任务: PyQCU configure init, verification, commit, main push, and tag-chain audit
- 日志文件: logs/v2026103123.txt
- 文件大小: 10340 bytes
- 触发原因: 任务完成
- 关键内容: 完成仓库 AGENTS 初始化、验证与 main 推送；dev107 因既有 tag 链祖先断裂按安全规则停止。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tag-dev108 - final - 2026-11-05 21:46:12 +0800
- 主任务: 创建本地 dev108 标签
- 日志文件: logs/v2026110521.txt
- 文件大小: 5345 bytes
- 触发原因: 任务完成
- 关键内容: 基于 dev107 创建本地 dev108，记录 KUPL dslash 优化、mempolicy 与线程绑核修复、rank-local slab 读取与鲲鹏 STREAM 归档；未推送远程
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## resume-run-20261105T080514.gnF1tz - final - 2026-11-06 00:24:03 +0800
- 主任务: 导出 run 20261105T080514.gnF1tz，并注入相关日志形成跨平台 resume 引导
- 日志文件: logs/resume-20261105T080514.gnF1tz.txt
- 文件大小: 25647 bytes
- 触发原因: 任务完成
- 关键内容: 固化 run/session 身份、Linux/macOS/PowerShell 恢复命令、KUPL QCU-MG 性能与失败路线、y76 检修断点、源码变体风险和 SHA-256 清单
- 验证: path, size, section anchors, UTF-8/LF, git diff --check
- 批次状态: complete
## kupl-hbm-20261106 - general - 2026-11-06 09:14:27 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化
- 日志文件: logs/v20261106091427.txt
- 文件大小: 4317 bytes
- 触发原因: 一般记录
- 关键内容: 修复 Legacy-MG cache C-order 摘要并建立 true-MG fail-closed/阻尼修正检查点
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-hbm-20261106 - stage - 2026-11-06 10:35:51 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化与 MG/BiCG 加速比验证
- 日志文件: logs/v202611061035.txt
- 文件大小: 5869 bytes
- 触发原因: 阶段成果
- 关键内容: true-MG 阻尼修正通过；完成 grid/MG 参数/L8-L16/L32 尝试；L24 MG 对 BiCGStab 未显示加速
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-hbm-20261106 - general - 2026-11-06 10:47:04 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化与 MG/BiCG 加速比验证
- 日志文件: logs/v20261106104704.txt
- 文件大小: 3176 bytes
- 触发原因: 一般记录
- 关键内容: L24 restart=10 true-MG 获得约 1.77x 同窗加速，独立真残差 PASS；全量 CTest 35/35
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-hbm-20261106 - general - 2026-11-06 11:44:36 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化与 MG/BiCG 加速比验证
- 日志文件: logs/v20261106114436.txt
- 文件大小: 2849 bytes
- 触发原因: 一般记录
- 关键内容: restart=50 初始 deflation 达到 L24 登录节点最低绝对耗时 0.947332 s，独立真残差 PASS；计算节点 pre-hook 仍阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-hbm-20261106 - stage - 2026-11-06 14:46:16 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化与 MG/BiCGStab 加速比验证
- 日志文件: logs/v202611061446.txt
- 文件大小: 11835 bytes
- 触发原因: 阶段成果
- 关键内容: 阶段性能简报：登录节点 true-MG 最低 0.947 s 且真残差 PASS，计算节点初始化异常仍阻断最终验收，L32 未验证
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-hbm-20261106 - stage - 2026-11-06 15:50:43 +0800
- 主任务: KUPL QCU-MG 24^3x64 c64 性能优化与 MG/BiCGStab 加速比验证
- 日志文件: logs/v202611061550.txt
- 文件大小: 6542 bytes
- 触发原因: 阶段成果
- 关键内容: HMPI Cartesian 拓扑挂起已由周期手工几何修复；计算节点 BiCGStab 213.44 s/PASS，MG 10 分钟无报告已终止
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-kunpeng-progress-20261110 - final - 2026-11-10 18:57:22 +0800
- 主任务: 鲲鹏真实环境进展汇报（性能数据+代码改动+硬件环境）到 docs
- 日志文件: logs/v2026111018.txt
- 文件大小: 6264 bytes
- 触发原因: 任务完成
- 关键内容: 汇总 2026-11-05~11-10 鲲鹏计算节点与登录节点性能数据、dev108 以来代码改动与硬件实测，写入 docs 并同步三处索引
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## qcu-l24-env-bw-20261111 - final - 2026-11-11 11:05:24 +0800
- 主任务: 并行派发子代理整理各计算环境配置与带宽统计，与 L24 性能对照归档
- 日志文件: logs/v2026111111.txt
- 文件大小: 4689 bytes
- 触发原因: 任务完成
- 关键内容: 3 子代理并行核查 7 个环境硬件字段与带宽口径，产出 2 份新文档；纠正 16×t24 下界性质、36 线程饱和点与 JSON 1000 倍量纲错误
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcu-release-kupl-fix-20261111 - final - 2026-11-11 13:31:07 +0800
- 主任务: 修复发布版 pyqcu KUPL 编译与双 libomp 崩溃，使 KUPL/Torch 双后端功能正常
- 日志文件: logs/v2026111113.txt
- 文件大小: 4576 bytes
- 触发原因: 任务完成
- 关键内容: 4 个实测缺陷修复：make.sh 平台库名/GNU 依赖、.dylib 查找、双 libomp 自动重链接、诊断不触发原生加载；源码态与安装版 selftest 双后端 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcu-release-0.1.14-20261111 - final - 2026-11-11 15:50:40 +0800
- 主任务: 检查本库功能与文档后发布 0.1.14 并打 stab63 标签
- 日志文件: logs/v2026111115.txt
- 文件大小: 7125 bytes
- 触发原因: 任务完成
- 关键内容: macOS 上完成功能/文档验证、0.1.14 版本推进与门禁修复，提交并推双远端，创建 stab63；PyPI 上传缺令牌阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcu-release-0.1.14-20261111 - final - 2026-11-11 15:57:27 +0800
- 主任务: 用 ~/env-key.sh 的令牌完成 0.1.14 的 PyPI 上架与在线复验
- 日志文件: logs/v2026111115-2.txt
- 文件大小: 4131 bytes
- 触发原因: 任务完成
- 关键内容: 0.1.14 已上架 PyPI；在线门禁 19/19，RTD 双语显示 0.1.14；干净安装复验通过并记录 PYTHONPATH 陷阱
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tag - final - 2026-11-12 13:31:52 +0800
- 主任务: ~tag: 创建并推送 dev111
- 日志文件: logs/v2026111213.txt
- 文件大小: 5599 bytes
- 触发原因: 任务完成
- 关键内容: dev111 创建、双远端推送与三端核验；历史链 bug45 遗留 BLOCK 仅报告
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## S1-S4 - stage - 2026-11-12 20:55:47 +0800
- 主任务: kupl-l24-hbm-scan-20261112
- 日志文件: logs/v202611122055.txt
- 文件大小: 7133 bytes
- 触发原因: 阶段成果
- 关键内容: 接管 screen 22627.lingsheng，修复远端 verify_status 初始化，独占节点复测 6 个 L24 用例并生成 docs/skills
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1-S4 - stage - 2026-11-13 00:59:48 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130059.txt
- 文件大小: 6088 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL L24 基线与候选 A/B、内核修复、远端 screen 自动注销阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1-S3 - stage - 2026-11-13 01:29:45 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130129.txt
- 文件大小: 4923 bytes
- 触发原因: 阶段成果
- 关键内容: 融合 lane 修复、本地 36/36 CTest、远端 screen 自动注销阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1-S3 - stage - 2026-11-13 01:40:20 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130140.txt
- 文件大小: 3746 bytes
- 触发原因: 阶段成果
- 关键内容: Schur 输出融合、本地 36/36 CTest、远端 screen 仍断线
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1-S3 - stage - 2026-11-13 01:49:55 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130149.txt
- 文件大小: 3504 bytes
- 触发原因: 阶段成果
- 关键内容: t-only Legacy-MG 32-rank geometry PASS、Schur fusion、远端 SSH 仍断开
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1-S3 - stage - 2026-11-13 01:56:40 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130156.txt
- 文件大小: 3372 bytes
- 触发原因: 阶段成果
- 关键内容: t-only Legacy-MG 32-rank PASS、Schur fusion、37/37 CTest、远端仍断线
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S4 - stage - 2026-11-13 02:22:41 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130222.txt
- 文件大小: 3470 bytes
- 触发原因: 阶段成果
- 关键内容: 最新树回归重启：local stencil 窗口 clamp 与 MG cache canonical SHA 修复待全量验证
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## S5 - stage - 2026-11-13 03:10:21 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130310.txt
- 文件大小: 7397 bytes
- 触发原因: 阶段成果
- 关键内容: MG 预构造 Clover parity 根因修复、真实 8-rank 消融、t2 lane 0.121 s 与全量回归
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S6 - stage - 2026-11-13 03:18:51 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130318.txt
- 文件大小: 3901 bytes
- 触发原因: 阶段成果
- 关键内容: t2 全门控容差扫描：本机真实 8-rank 中位 0.092582 s / 25 it / PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S7 - general - 2026-11-13 07:33:05 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113073305.txt
- 文件大小: 2357 bytes
- 触发原因: 一般记录
- 关键内容: 验收口径修正为仅 Kunpeng 单计算节点 L24；screen keepalive 已启动且远端 top 前台禁止注入
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S8 - stage - 2026-11-13 09:00:50 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130900.txt
- 文件大小: 5564 bytes
- 触发原因: 阶段成果
- 关键内容: 恢复 L24 优化：0.2812 s 基线、t2 0.2664 s、dslash 5.58 GB/s·rank 与 19-20 GB/s·rank 峰值
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S9 - stage - 2026-11-13 09:26:36 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130926.txt
- 文件大小: 4196 bytes
- 触发原因: 阶段成果
- 关键内容: OMP ACTIVE 1.28×，dslash 7.96 GB/s·rank、clover 40.24 GB/s·rank，最优 0.2071 s
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S10 - stage - 2026-11-13 09:46:37 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v202611130946.txt
- 文件大小: 7437 bytes
- 触发原因: 阶段成果
- 关键内容: cn19699 32r×16t ACTIVE 0.188526 s 最优；build-fast/block-dslash 均在噪声内；MG coarse-cache 仍阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S11 - general - 2026-11-13 10:11:40 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113101140.txt
- 文件大小: 4147 bytes
- 触发原因: 一般记录
- 关键内容: t18 0.183044 s 为当前最优；docs/skills 已登记并审计 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S12 - final - 2026-11-13 12:04:10 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v2026111312.txt
- 文件大小: 7639 bytes
- 触发原因: 任务完成
- 关键内容: t18 五次重复中位 0.186230 s；CTest 37/37、pytest 67、form 审计 PASS；代码已提交，待 docs/logs 提交与 dev112
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## S13 - general - 2026-11-13 13:07:01 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113130701.txt
- 文件大小: 3838 bytes
- 触发原因: 一般记录
- 关键内容: kupl-l24-opt-20261113
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## S14 - general - 2026-11-13 13:34:04 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113133404.txt
- 文件大小: 4974 bytes
- 触发原因: 一般记录
- 关键内容: 生产 dslash 分解修正：split-boundary 路径就地计时，作业 2114720 halo 0.007918/interior 0.018824/wait 0.022757/boundary 0.008081 s；CTest 37/37
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S15 - general - 2026-11-13 16:02:40 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113160240.txt
- 文件大小: 4797 bytes
- 触发原因: 一般记录
- 关键内容: t2 z-block dslash 修复 lane 偏移/wrap 邻居/time backward halo gauge；c64 相对差 4.59e-08 与 4.35e-08，CTest 38/38，A/B 中位差 0.47% 保持 opt-in，提交 1ad6ed7e
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S16 - general - 2026-11-13 16:47:31 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113164731.txt
- 文件大小: 3838 bytes
- 触发原因: 一般记录
- 关键内容: R3/R4 参数 A/B 负结果：spin=1000 中位差仅 0.26%，spin=30000 与 KUPL_HALO_DEDUP_PACK=0 均为噪声级或略差，默认配置不变
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S17 - general - 2026-11-13 18:36:22 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113183622.txt
- 文件大小: 3954 bytes
- 触发原因: 一般记录
- 关键内容: 9 样本中位 0.184694 s；SKEW 显示 wait 0.762 ms 与 arrival 相关 +0.26（通信而非偏斜）；共享 halo 原型 CTest 超时已回退；CTest 38/38
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S18 - general - 2026-11-13 19:39:56 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113193956.txt
- 文件大小: 2481 bytes
- 触发原因: 一般记录
- 关键内容: boundary_lanes=0 慢 22%（默认必要）；t_local_in_part1 5+5 差 0.68% 但顺序未随机化，判为噪声；默认不变
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S19 - general - 2026-11-13 20:06:24 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113200624.txt
- 文件大小: 2102 bytes
- 触发原因: 一般记录
- 关键内容: pack6=1 dslash 中位 0.096633 s、solve 0.139138 s；pack6=0 为 0.213639/0.266636 s，慢 2.21x/1.92x
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S20 - general - 2026-11-13 20:30:07 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113203007.txt
- 文件大小: 1909 bytes
- 触发原因: 一般记录
- 关键内容: 晚间 6 样本中位 0.186925 s，比 9 样本基线高 1.2%，无显著漂移；§13 结论与差距分析固化
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S21 - general - 2026-11-13 20:38:14 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113203814.txt
- 文件大小: 1934 bytes
- 触发原因: 一般记录
- 关键内容: 鲲鹏登录节点 CTest 33/38，5 项因 OpenMPI affinity 限制失败；写入 §12.4 口径说明
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S22 - general - 2026-11-13 20:40:34 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113204034.txt
- 文件大小: 2378 bytes
- 触发原因: 一般记录
- 关键内容: 阶段进度：z-block 修复、参数/rank 扫描、9 样本基线 0.184694 s、wait 归因、pack6 2.21x；本轮转向逐邻居序号的共享内存 halo
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S23 - general - 2026-11-13 22:31:59 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113223159.txt
- 文件大小: 2755 bytes
- 触发原因: 一般记录
- 关键内容: 共享内存 halo（序号+双缓冲）与 MPI 逐位一致，2/4 rank PASS，默认 CTest 38/38；远端 3+3 A/B 因 SSH 停滞待读
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S24 - general - 2026-11-13 22:39:40 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113223940.txt
- 文件大小: 2101 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 自旋加 30 s 上限与失败错误、启用日志；新增 4-rank 对角测试，全量 CTest 40/40
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S25 - general - 2026-11-13 22:42:13 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113224213.txt
- 文件大小: 1638 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 在 4 线程/rank、2/4 rank 下 PASS；文档同步多线程覆盖
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S26 - general - 2026-11-13 22:43:50 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113224350.txt
- 文件大小: 1876 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 下 NumPy 差分 ABI 测试 c64/c128 PASS（x 分解、2 线程），覆盖非时间面与 Laplacian
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S27 - general - 2026-11-13 22:44:29 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113224429.txt
- 文件大小: 2756 bytes
- 触发原因: 一般记录
- 关键内容: 阶段收尾：共享 halo 超时/4-rank/多线程/NumPy 差分全通过；CTest 40/40、pytest 67；远端 SSH 断开，A/B 未验证
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S28 - general - 2026-11-13 22:50:46 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113225046.txt
- 文件大小: 1863 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 的 dedup 分支 2/4 rank PASS；block dslash/Schur/solve 独立参考 c64/c128 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S29 - general - 2026-11-13 22:51:20 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113225120.txt
- 文件大小: 1406 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 与 z-block/part1off/blaneoff 三条分支组合均 PASS（2 rank）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S30 - general - 2026-11-13 22:53:32 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113225332.txt
- 文件大小: 2866 bytes
- 触发原因: 一般记录
- 关键内容: 八小时窗口收尾：默认配置为局部最优（中位 0.1847 s，差距 1.85x）；共享 halo opt-in 本地全验证；远端 A/B 与推送仍阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S31 - general - 2026-11-13 23:02:53 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113230253.txt
- 文件大小: 2169 bytes
- 触发原因: 一般记录
- 关键内容: -Wall -Wextra 审查发现共享 halo 对 std::complex 的 memset 告警，改为仅清零计数词；本文件 0 告警，全量 CTest 40/40
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S32 - general - 2026-11-13 23:10:52 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113231052.txt
- 文件大小: 1745 bytes
- 触发原因: 一般记录
- 关键内容: 新增 shm_halo_dedup 与 python_shm_abi 两个 CTest 门；套件 42/42
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S33 - general - 2026-11-13 23:11:24 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113231124.txt
- 文件大小: 1483 bytes
- 触发原因: 一般记录
- 关键内容: 核对并修正文档中的 CTest 计数语境（38 为当时规模、42 为当前、33 为登录节点口径）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S34 - general - 2026-11-13 23:14:02 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113231402.txt
- 文件大小: 1605 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 启用日志增加 slot_bytes（4x2x4x2 示例 49408 B）；全量 CTest 42/42
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S35 - general - 2026-11-13 23:15:16 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113231516.txt
- 文件大小: 1604 bytes
- 触发原因: 一般记录
- 关键内容: 生产局部格点实测共享槽 21233920 B/rank（约 20.25 MiB），32 rank 约 648 MiB
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S36 - general - 2026-11-13 23:22:02 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113232202.txt
- 文件大小: 2149 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo：UBSAN 2/4 rank 0 runtime error 且 PASS；Legacy-MG levels/deflate/restart 全部 PASS（verify=0）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S37 - general - 2026-11-13 23:28:29 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113232829.txt
- 文件大小: 1304 bytes
- 触发原因: 一般记录
- 关键内容: 生产局部格点 24x24x24x2（2 rank、4 线程）UBSAN+共享 halo：0 runtime error、PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S38 - general - 2026-11-13 23:35:24 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113233524.txt
- 文件大小: 1450 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 重复运行：2 rank 20/20、4 rank 10/10 全部 PASS，无间歇失败
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S39 - general - 2026-11-13 23:44:48 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113234448.txt
- 文件大小: 2216 bytes
- 触发原因: 一般记录
- 关键内容: ASAN：2 rank 与生产几何 0 报告 PASS；4 rank 段错误在默认 MPI 路径同样复现且无报告，判为环境问题
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S40 - general - 2026-11-13 23:50:39 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261113235039.txt
- 文件大小: 1998 bytes
- 触发原因: 一般记录
- 关键内容: 4 rank ASAN 换 BTL 仍段错误（环境）；新增 §14.1 验证矩阵（11 行）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S41 - general - 2026-11-14 00:08:44 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261114000844.txt
- 文件大小: 2523 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo A/B：wall 0.154389 对 0.180999 s（-14.7%），wait 4.3x 降低，残差/迭代不变；单节点默认开启，默认与回退 CTest 均 42/42
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S30 - general - 2026-11-14 00:51:06 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261114005106.txt
- 文件大小: 2739 bytes
- 触发原因: 一般记录
- 关键内容: 共享 halo 8+8 样本中位 0.154883 对 0.181733 s（-14.77%），区间不重叠；wait 0.164 对 0.775 ms；残差与迭代一致
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S31 - general - 2026-11-14 00:53:01 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261114005301.txt
- 文件大小: 1733 bytes
- 触发原因: 一般记录
- 关键内容: 阶段状态：共享 halo 中位 0.154883 s（-14.77%），CTest 42/42，dev141；下一轮多节点回退验证与技能最优值同步
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S32 - general - 2026-11-14 01:01:27 +0800
- 主任务: kupl-l24-opt-20261113
- 日志文件: logs/v20261114010127.txt
- 文件大小: 2516 bytes
- 触发原因: 一般记录
- 关键内容: 两节点回退作业因 mpirun 缺 hostfile 失败（RC=255），回退仅代码审查；技能 L24 表更新为 0.154883 s
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S1 - final - 2026-11-14 09:58:24 +0800
- 主任务: kupl-qcu 接手：算法差异、扩展性巡查、节点核验与 SU(3) 经验
- 日志文件: logs/v2026111409.txt
- 文件大小: 10575 bytes
- 触发原因: 任务完成
- 关键内容: 交付 3 份 docs 与技能经验；18 节点均 1.55/2.0 GHz；强扩展 32 rank 相对 4 rank 2.63x；SU(3) 重构慢 1.56-2.05x
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## wsl-dns-fix - final - 2026-11-14 10:00:49 +0800
- 主任务: 修复 WSL2 mirrored+VPN 环境下 DNS 解析失效并交付家目录修复与验证脚本
- 日志文件: logs/v2026111410.txt
- 文件大小: 5932 bytes
- 触发原因: 任务完成
- 关键内容: 定位 10.255.255.254 DNS 隧道失效根因，交付 /home/zhangxin/fix-wsl-dns.sh 并逐分支验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## wsl-dns-fix - stage - 2026-11-14 10:45:37 +0800
- 主任务: 移除 fix-wsl-dns.sh verify 中导致阻塞的 Git 验证段
- 日志文件: logs/v202611141045.txt
- 文件大小: 3462 bytes
- 触发原因: 阶段成果
- 关键内容: 删除 git ls-remote 验证，verify 降至 1.96s 且 4/4 通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S2 - stage - 2026-11-14 11:44:18 +0800
- 主任务: KUPL 点源（全1）L24/L32 重测与 OPAL_PREFIX 修复
- 日志文件: logs/v202611141144.txt
- 文件大小: 4419 bytes
- 触发原因: 阶段成果
- 关键内容: OPAL_PREFIX 缺失导致 mpirun 选项失效；全1点源 L24 0.171331 s/11it、L32 0.348549 s/12it 均 PASS；单样本
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S3 - stage - 2026-11-14 11:53:14 +0800
- 主任务: KUPL P1 shm halo 零拷贝实现与 A/B
- 日志文件: logs/v202611141153.txt
- 文件大小: 4203 bytes
- 触发原因: 阶段成果
- 关键内容: 实现 KUPL_SHM_HALO_ZEROCOPY（默认关）+ halo pack/sync/copy 拆分；CTest 11/11 两组；本地 A/B 零拷贝慢 5.9%/5.6%/0.9%，保持默认关闭
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S4 - stage - 2026-11-14 12:15:15 +0800
- 主任务: KUPL shm halo 零拷贝鲲鹏 A/B 与分项 profile
- 日志文件: logs/v202611141215.txt
- 文件大小: 3122 bytes
- 触发原因: 阶段成果
- 关键内容: 鲲鹏 zc=0 0.180983 s vs zc=1 0.172885 s（-4.47%），11 it、真残差逐位一致；分项 pack 40.6ms/copy 6.6ms；默认仍关闭待重复
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S5 - stage - 2026-11-14 12:41:19 +0800
- 主任务: KUPL 点源 3 样本中位、TH 扫描与 LIME 校验
- 日志文件: logs/v202611141241.txt
- 文件大小: 3330 bytes
- 触发原因: 阶段成果
- 关键内容: L24 中位 0.173362 s/L32 0.348549 s（各3样本，PASS）；TH9/16/18=0.215964/0.182221/0.173362 s；LIME 19,327,493,568 B 校验通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S6 - stage - 2026-11-14 13:29:21 +0800
- 主任务: KUPL 零拷贝3样本、L32 TH、src/dest 协议与两节点阻塞
- 日志文件: logs/v202611141329.txt
- 文件大小: 3301 bytes
- 触发原因: 阶段成果
- 关键内容: zc0/zc1 中位 0.173362/0.172885（差0.28%，默认关）；L32 TH9/16/18=0.460573/0.352243/0.348549；dest 已保存；两节点 ssh 阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## S7 - stage - 2026-11-14 15:51:01 +0800
- 主任务: KUPL L24 MG cache 与参数扫描
- 日志文件: logs/v202611141551.txt
- 文件大小: 6603 bytes
- 触发原因: 阶段成果
- 关键内容: L24 cache 493.638s/143,335,424B PASS；32r MG restart1 0.135579s（比 BiCGStab 中位 0.173362s 快21.8%）；restart 1/3/6 差0.5% 单样本；L32 仍阻塞；第二轮 running
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kunpeng-matrix-scope-20261115 - final - 2026-11-15 17:08:00 +0800
- 主任务: KUPL 鲲鹏矩阵本轮范围裁定落档（MPI h5py 接口检查、放弃项、L32 source/cache、队列状态）
- 日志文件: logs/v20261115-3.txt
- 文件大小: 11716 bytes
- 触发原因: 任务收口（只写 docs/skills/数据侧登记，不改代码、不 commit/push）
- 关键内容: 新增 docs/kupl_matrix_scope_20261115.md；matrix/rootcause 追加裁定并纠正 L32 gauge 文件身份；新增 known_skips.json、刷新 quarantine.json；5 个技能 + docs/AGENTS.md + 2 份 docs 映射同步
- 验证: audit-docs-skills PASS(52/36)、git diff --check 干净、form-audit 仅 1 个既有 TAG_NAME_IN_PATH 警告
- 批次状态: complete
## kunpeng-matrix-log-completion-20261115 - final - 2026-11-15 17:31:00 +0800
- 主任务: 在 bg-36 的 logs/v20261115.txt 基础上补全/纠错时间线、失败根因、放弃项、调度/环境、输入不可变与未完成项
- 日志文件: logs/v20261115-4.txt
- 文件大小: 28713 bytes
- 触发原因: 任务收口（只写 logs，不改 docs/skills/代码/数据，不 commit/push）
- 关键内容: 42 行快照未变（37 solve = 31 PASS + 6 FAIL、L32 0 PASS、L24 0.2405/0.3497、c128 0.4756）；补 16:28 输入修复、16:32/16:33 两条快照后 PASS、job 2133396 17:01:36 dkill FAIL、thread9 k9_16x9_c64 +7 行、16×36 3 行+2 pending、kall_l32_bi/mg RUNNING、bg-29/bg-39；8 处口径纠错 + 11 条未完成项
- 验证: rows=42/reports=31、输入与 cache 哈希逐条对账、脚本行号核对、体量 1.8M/340K/144K 且 0 个 .h5、行尾空白/制表符/冲突标记均为 0
- 批次状态: complete
## absorb-20261201 - final - 2026-12-01 15:32:35 +0800
- 主任务: 吸收 kappa/u_0 设备一致性、CMake 缓存、QUDA/SKIP 语义与登录节点纪律到 docs/skills/logs
- 日志文件: logs/v2026120115.txt
- 文件大小: 11558 bytes
- 触发原因: 任务完成
- 关键内容: 14 文件 +165/-6；docs=61 skills=36 审计与 form 审计双 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 20261202-quda-pyqcu-parity - stage - 2026-12-02 23:31:19 +0800
- 主任务: QUDA/PyQCU 5 功能面对照：stout/Laplacian/边界相位/MRHS 的修复、验证与可审计台账归档
- 日志文件: logs/v202612022331.txt
- 文件大小: 30702 bytes
- 触发原因: 阶段成果
- 关键内容: stout NPU parity 修复与 dir_ignore、Laplacian matvec/特征向量/块 Krylov/MRHS 门面、KUPL 四方向边界相位（通道 INACTIVE + 与 MG 粗层冲突）、stdlib docs 与环境修复、QUDA c128 1-rank 首个 PASS；建立 60 格完成度台账（PASS 7/缺失 24/阻塞 4/未验证 25）+ 9 缺陷 + 13 未验证项
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## nsls-feature-correctness - stage - 2026-12-03 16:41:37 +0800
- 主任务: 四个 KUPL 特性正确性实测与 MRHS 遗留问题归档
- 日志文件: logs/v202612031641.txt
- 文件大小: 9841 bytes
- 触发原因: 阶段成果
- 关键内容: stout/laplace/boundary/mhrs 22 项 PASS；KUPL MRHS 能力缺口归档
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## v1-boundary-phase-20261204 - stage - 2026-12-04 04:37:55 +0800
- 主任务: PyQCU 下一批次：B2 构建恢复、V1 四方向边界相位（t 方向）验证、B3 PyQUDA 导入修复
- 日志文件: logs/v202612040437.txt
- 文件大小: 6930 bytes
- 触发原因: 阶段成果
- 关键内容: 构建 34/34 成功；V1 相位 ±1 × grid 1/2 全 PASS（vs torch 1.2e-6）；记录 SU(3) 输入与本地格点 ABI 两条硬约束；QUDA probe 通过、正式用例 c64 卡住待查
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## quda-parity-20261204 - stage - 2026-12-04 05:13:28 +0800
- 主任务: PyQCU QCU↔QUDA 必要条件验证：QUDA 子进程修复、1/2/4 rank 同输入矩阵、Wilson 自旋基 V 闭环
- 日志文件: logs/v202612040513.txt
- 文件大小: 6957 bytes
- 触发原因: 阶段成果
- 关键内容: QUDA child 修复后 ok:true；矩阵 QCU/QUDA 1/2/4 rank 均 PASS；朴素解差 0.7311、独立残差 0.6229；源+解同时 V⁻¹ 变换后 6.766e-7 PASS；新增 --spin-transform 并重跑矩阵
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## feature-gap-20261204 - general - 2026-12-04 05:20:40 +0800
- 主任务: PyQCU 五功能面 × 三后端 × c64/c128 × MPI 的实现缺口盘点（子代理只读调查）
- 日志文件: logs/v20261204052041.txt
- 文件大小: 4379 bytes
- 触发原因: 一般记录
- 关键内容: F1–F5 均无已通过的 QUDA numeric parity；F4 边界 QUDA rel=0.866、F5 MRHS rel=8.57e-3 未闭合；P0 为 QUDA t_boundary 对照、Laplacian adapter 多 rank grid、KUPL stout 重跑、边界相位正式门
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## quda-parity-green-20261204 - stage - 2026-12-04 05:26:42 +0800
- 主任务: PyQCU QCU↔QUDA 必要条件：同输入 1/2/4 rank c128 矩阵全绿
- 日志文件: logs/v202612040526.txt
- 文件大小: 5538 bytes
- 触发原因: 阶段成果
- 关键内容: 干净矩阵 status=PASS/all_gates_pass=true；QCU 18/19/19 it、残差 4.70/5.71/4.37e-7；QUDA 17 it、6.77e-7；UUID 全匹配；自旋基 V+rocm-smi UUID 修复已固化
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## p0-laplacian-quda-child-20261204 - general - 2026-12-04 05:38:05 +0800
- 主任务: PyQCU P0 修复：Laplacian adapter 多 rank grid、QUDA child dslash parity
- 日志文件: logs/v20261204053806.txt
- 文件大小: 4024 bytes
- 触发原因: 一般记录
- 关键内容: Laplacian adapter 2 rank 修复并实测 rel=6.93e-17；QUDA child dslash parity 修复后两半非零；dslash 与 torch 仍不成比例（F2/算符语义待校准）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## quda-tier0-closed-20261204 - stage - 2026-12-04 10:36:50 +0800
- 主任务: PyQCU 正式 QUDA tier-0 用例闭环：c128/c64 dslash 与 BiCGStab
- 日志文件: logs/v202612041036.txt
- 文件大小: 5427 bytes
- 触发原因: 阶段成果
- 关键内容: c128 solve 6.51e-9/30it、dslash 2.15e-16；c64 solve 4.18e-5/16it、dslash 8.37e-7；overall 双精度全 PASS；修复 srun 嵌套 child 挂起、导入路径、KAPPA/mass、自旋基 S、parity、c64 dtype
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## f4-boundary-20261204 - stage - 2026-12-04 11:30:08 +0800
- 主任务: PyQCU F4 四方向边界相位与 QUDA t_boundary=±1 同源对照闭环
- 日志文件: logs/v202612041130.txt
- 文件大小: 3995 bytes
- 触发原因: 阶段成果
- 关键内容: QUDA t_boundary ±1 dslash 经源+解 S 变换后 vs torch 2.76e-16；相位效应 0.2488343806847257 vs 0.2488343806847258；旧 rel=0.866 为缺 S 假阴性
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-stout-readme-20261204 - general - 2026-12-04 11:45:24 +0800
- 主任务: PyQCU P0：KUPL stout 当前库多 rank 复核 + pyqcu.test README 契约更新
- 日志文件: logs/v20261204114525.txt
- 文件大小: 3267 bytes
- 触发原因: 一般记录
- 关键内容: KUPL stout c64/c128 1/2/4 rank 全 PASS、2/4 vs 1 逐位一致；根因是缺 PYQCU_PROCESS_GRID；README 更新为 28 用例/quda/compare/SKIP token/无 srun 规则
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## review-fixes-20261204 - general - 2026-12-04 12:01:35 +0800
- 主任务: PyQCU 复核修复：QUDA child t_boundary/构造器、spin 工具、Laplacian grid 文档、manifest/rocm-smi 加固
- 日志文件: logs/v20261204120135.txt
- 文件大小: 4244 bytes
- 触发原因: 一般记录
- 关键内容: 按差分子代理 P1/P2/P3 修完 t_boundary、getDslash 移除、spin 注释/路径、manifest spin、rocm-smi；重验 F4 2.76e-16 与正式 QUDA c128/c64 全 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## stout-lap-docs-20261204 - general - 2026-12-04 12:07:16 +0800
- 主任务: PyQCU：QUDA stout parity、4-rank Laplacian x-split、docs 批量更新
- 日志文件: logs/v20261204120716.txt
- 文件大小: 3328 bytes
- 触发原因: 一般记录
- 关键内容: QUDA stoutSmear vs torch rel 8.59e-15；4-rank Laplacian x-split rel 9.64e-17；docs 10 文件更新（保留历史+12-04 注记），审计仅既有结构告警
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## d7-boundary-phase-20261204 - general - 2026-12-04 13:08:29 +0800
- 主任务: PyQCU D7：四方向边界相位进入正式测试端口（KUPL + CUDA/DCU）
- 日志文件: logs/v20261204130829.txt
- 文件大小: 4305 bytes
- 触发原因: 阶段成果
- 关键内容: kupl/cuda dslash 周期与反周期 c64 均 PASS，boundary_phase 记录正确；离线判据排除“逐位相同残差=未生效”的误判
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## d7-closure-20261204 - general - 2026-12-04 15:23:00 +0800
- 主任务: PyQCU D7 收尾（KUPL/CUDA native 相位决定性探针）与 D 项状态核对
- 日志文件: logs/v202612041523.txt
- 文件大小: 3919 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA native 周期 vs 反周期输出差 0.2488，KUPL 0.3480；两相位对 torch 参考 1e-06/6e-08；D2–D12 除 D1 外均已完成
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## four-direction-phase-laplacian-20261204 - general - 2026-12-04 16:10:00 +0800
- 主任务: 四方向边界相位（torch/KUPL/CUDA）与 4-rank 默认网格 Laplacian 门
- 日志文件: logs/v202612041610.txt
- 文件大小: 4844 bytes
- 触发原因: 阶段成果
- 关键内容: torch 四方向相位站点级 rel=0.0；KUPL x/全反周期 PASS；CUDA x/y/z/全反周期 PASS 且 norm 各不相同；4-rank 默认 [2,1,2,1] z-split Laplacian rel=7.30e-17
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## perambulator-layout-20261204 - general - 2026-12-04 16:18:00 +0800
- 主任务: perambulator 0.86% 差异定位（正式 child 通过 vs 保存解协变失败）
- 日志文件: logs/v202612041618.txt
- 文件大小: 3833 bytes
- 触发原因: 阶段成果
- 关键内容: 正式 QUDA clover PASS 7e-09；正式 child 在 perambulator gauge 上 4e-11；转换逐位一致；剩余矛盾待同进程四联残差
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## peramb-rankmap-d7-20261204 - general - 2026-12-04 16:07:00 +0800
- 主任务: perambulator 4-rank 一致性根因修复、四方向边界相位矩阵收尾、qcu/quda 解级差异定位
- 日志文件: logs/v202612041607.txt
- 文件大小: 9042 bytes
- 触发原因: 阶段成果
- 关键内容: rank 映射 x-fastest→t-fastest，4-rank qcu/quda 与 1-rank 从 4.5e-3/3.9e-3 收敛到 2.4e-15/2.7e-15；KUPL/CUDA 相位矩阵全 PASS；QUDA 改为直接 S 旋转源 + 逐 slot invert
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kupl-matrix-cells-20261204 - stage - 2026-12-04 16:59:19 +0800
- 主任务: KUPL F1/F2/F3 矩阵格补测（stout 多 rank、Laplacian 单 rank、eigenpairs c64/c128）
- 日志文件: logs/v202612041659.txt
- 文件大小: 7216 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL stout np1/2/4 × c64/c128 全 PASS 且多 rank 逐位 0.0；KUPL Laplacian 单 rank c64/c128 复测 OK；KUPL eigenpairs c64/c128 56 步收敛；P6 定性为 c64 atol 选择问题；c64 MRHS 经 c128 独立重算 8.3e-7–9.6e-7；最终 perambulator QCU vs QUDA 1/2/4 rank 均 rel=1.79e-11（t_boundary=-1、stout 10 步、[16,16,16,32]）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## perambulator-gauge-order-20261204 - general - 2026-12-04 17:03:10 +0800
- 主任务: perambulator QUDA/torch 对照闭环：gauge 生成顺序根因、S 旋转源与逐槽单解
- 日志文件: logs/v202612041703.txt
- 文件大小: 5445 bytes
- 触发原因: 阶段成果
- 关键内容: gauge 在 pyquda.init 后生成会得到不同规范场（maxabs 0.76）；改为 init 前 + CPU 生成后，8³×16 P 2.77e-12、16³×32 1/2/4 rank P 2.59e-12
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## taskbook-peramb-ne4-20261204 - taskbook - 2026-12-04 19:46:27 +0800
- 主任务: 下一批次任务书：ne=4 perambulator 的机时方案（保留项）
- 日志文件: logs/v20261204194627.txt
- 文件大小: 6964 bytes
- 触发原因: 后续任务书
- 关键内容: ne=1 已 2.59e-12、ne=2 已 4.96e-10；ne=4 仅 QUDA 侧完成（6.46e-11/405 iter），qcu 侧因 16³×32 单 rank 纯 torch >30 min 未取得数据；给出拆本征/降格点/换后端三方案与验收判据
- 验证: path, size, required sections, conflict markers
- 批次状态: pending
## peramb-merge-ne2-20261204 - general - 2026-12-04 19:46:43 +0800
- 主任务: 分支 perambulator 修复合并回主检出、matMultiSrc 覆写遗留修复、16³×32 ne=2 矩阵
- 日志文件: logs/v20261204194643.txt
- 文件大小: 4398 bytes
- 触发原因: 阶段成果
- 关键内容: 小格 t=0/t=3 双源 1.23e-11；16³×32 ne=2 双本征 1/2/4 rank 全 PASS，qcu vs QUDA 均 4.96e-10、分区 ≤4.6e-15；tier-0 快速门 23/23 PASS；ne=4 超出 30 min 作业预算记为限制
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## peramb-merge-ne2-20261204 - general - 2026-12-04 19:45:37 +0800
- 主任务: perambulator 修复合并回主检出、matMultiSrc 克隆补修、16^3x32 ne=2 1/2/4 rank 对照
- 日志文件: logs/v20261204194537.txt
- 文件大小: 8741 bytes
- 触发原因: 阶段成果
- 关键内容: 分支五项修复合入主检出并补修 matMultiSrc 覆写；4^4x8 双源 P 1.23e-11；16^3x32 ne=2 的 qcu-vs-QUDA 4.96e-10、分区一致性 1.6e-15；主检出 --quick 23/23 PASS；ne=4 在 8^3x16 闭环 4.26e-10；CUDA 五方向相位全 PASS；16^3x32 ne=4 闭环 3.88e-10；十轮复查完成（修复 1 处生产路径调试打印）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## peramb-merge-ne2-20261204 - general - 2026-12-04 19:45:45 +0800
- 主任务: perambulator 修复同步回主检出、matMultiSrc 覆写补修、16³×32 ne=2 双本征六档矩阵
- 日志文件: logs/v20261204194545.txt
- 文件大小: 5312 bytes
- 触发原因: 阶段成果
- 关键内容: 小格 4⁴×8 双源 qcu vs QUDA 1.23e-11；16³×32 ne=2 双本征 1/2/4 rank 全 PASS，qcu vs QUDA 4.961e-10（三档一致）、rank 一致性 3.1–4.6e-15；ne=4 纯 torch 超 30 min 预算
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## peramb-ne2-matrix-20261204 - general - 2026-12-04 19:53:31 +0800
- 主任务: perambulator 修复合并入主检出，并补 ne=2 多源 16³×32 1/2/4 rank 验收矩阵
- 日志文件: logs/v20261204195331.txt
- 文件大小: 3982 bytes
- 触发原因: 阶段成果
- 关键内容: 合并后 4⁴×8 双源 qcu-vs-quda 1.23e-11；16³×32 ne=2 三档均 4.96e-10，rank 一致性 3.1e-15/3.7e-15；修复合并版 matMultiSrc 覆写 solution 的回归；ne=4 单 rank 超 30 min 记录为规模边界
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## next-batch-taskbook-20261204 - taskbook - 2026-12-04 21:37:19 +0800
- 主任务: 下一批次任务书：Laplacian 多 rank 测试补齐 + 表驱动相位收尾
- 日志文件: logs/v20261204213719.txt
- 文件大小: 42067 bytes
- 触发原因: 任务书
- 关键内容: Lap 多 rank 现有证据与正式端口不调原生 Lap 的原因（MPI_ABORT）；表驱动相位 set_ptrs[100] 收尾项；三端带奇偶的 qcu-mrhs（M1-M5，含「单源本就奇偶、只缺批量」的前提更正与 M3 的内核级实现方案）与真实组态（L24/L32/L48 LIME + stout + t 反周期）上的三端奇偶 multigrid（MG1-MG4，含「现有 MG 全部慢于 fine-only」的 E12 证据与必须回答的加速问题）；P0/P1/P2 优先级与验收清单；2026-12-05 重写 MG 章节（正确性已修，CG+MG 外层为唯一阻塞项，附 QUDA 28 it 基准与已排除的 7 类假设）
- 验证: path, size, required sections, conflict markers
- 批次状态: planned
## table-driven-phase-20261204 - general - 2026-12-04 22:37:56 +0800
- 主任务: 边界相位改为 set_ptrs 表驱动（三端统一），并修通 KUPL 表传递
- 日志文件: logs/v20261204223756.txt
- 文件大小: 6115 bytes
- 触发原因: 阶段成果
- 关键内容: set_ptrs 扩到 101、槽 100 为四位相位掩码；KUPL 四层调用链打通；发现并修复「槽键≠表首地址」与「绑定优先加载包内旧库」两处缺陷；表驱动在 KUPL（rel 0.351）与 CUDA/DCU（rel 0.248）实测生效
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## lap-mpi-cuda-tier0-20261204 - general - 2026-12-04 23:35:51 +0800
- 主任务: Laplacian 多 rank 数值门（KUPL + CUDA）、新库上 CUDA tier-0 重跑
- 日志文件: logs/v20261204233551.txt
- 文件大小: 8201 bytes
- 触发原因: 阶段成果
- 关键内容: Laplacian 2/4 rank 与 1 rank 一致（KUPL 7.3e-17~1.0e-16、CUDA 1.39e-16，含此前缺的 4 rank [2,1,2,1] z-split）；新库 f217fcb7 上 cuda tier-0 三例全 PASS；表驱动相位六档矩阵两端逐档生效；奇偶(MATPC) MRHS 在 torch 打通，B×dtype 八档全部闭环（迭代近半：c64 24–26 vs 48–52、c128 44–47 vs 84–93），多 rank 仅证明 rank 无关、未做域分解
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## mg-mpi-diagnosis-20261205 - general - 2026-12-05 02:00:00 +0800
- 主任务: MG 判据口径更正、多 rank 分域方案、发布门 13/13
- 日志文件: logs/v20261205020000.txt
- 文件大小: 5274 bytes
- 触发原因: 阶段成果
- 关键内容: MG 首要判据改为外层迭代数（59 次说明 V-cycle 无效）；OOM 正解是多 rank 分域（原生 MG 有 coarse halo，需按 local rank 绑卡）；MG setup 在 L24x64 上 1500 s 未完成（决定性：目前无实用价值），须先量 setup 时间构成再提交长作业；twine/sphinx 装齐后发布门 13/13
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## release-0.1.22-20261205 - release - 2026-12-05 18:11:43 +0800
- 主任务: PyQCU 0.1.22 发布（PyPI + GitLab + Gitee + 标签）
- 日志文件: logs/v20261205181143.txt
- 文件大小: 3426 bytes
- 触发原因: 发布
- 关键内容: sdist 1,199,775 B sha256 69d244ad 上传 PyPI 成功；发布门 13/13；main 与 dev149/test48 同步双远端，三端 commit 6c3cda36 一致
- 验证: path, size, required sections, conflict markers
- 批次状态: released

## mg-native-phase-20261206 - general - 2026-12-06 18:06:59 +0800
- 主任务: 三端 QCU 的 MG 粗空间构建器支持四方向边界相位（原生 C++ 实现，不使用 torch 回退）
- 日志文件: logs/v20261206180659.txt
- 文件大小: 10244 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA 窗口扩全跨度+原点锚定+HopPhase 内核，粗算子 vs 精确 P^H S P 8e-16；8^3x16/16^3x32 c128+stout+t 反周期 MG 全 PASS，native/torch 解一致 1.3e-9；KUPL 1/2/4-rank 反周期完整链路全 PASS（6.8292/6.8314/6.8307e-7，分区解 rel≈1.02e-7）；分布式 builder 补边界 link 取负；澄清 max-iter 耦合、修复 100 槽 set_ptrs 越界与 bcast 缩进
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## mg-handover-20261206 - handover - 2026-12-06 03:00:00 +0800
- 主任务: MG 交接任务书（2×3 消融、CA-GCR、null-vector、三端重命名、多 rank 缺陷清单），并含 2026-12-06 18:xx 原生反周期 MG builder 交付追加
- 日志文件: logs/v20261206030000.txt
- 文件大小: 36101 bytes
- 触发原因: 阶段成果
- 关键内容: 2×3 消融与 CA-GCR 结论、null-vector 调参、三端 GCR→FGMRES 重命名、CUDA 原生 builder；追加 CUDA/KUPL 原生反周期构建（CUDA 粗算子 8e-16 精确、KUPL 2-rank 分布式 stencil 与 1-rank 逐位一致）、KUPL 多 rank null-vector 既有失败与 bcast 缩进修复
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## peramb-ne4-1632-20261206 - general - 2026-12-06 19:45:36 +0800
- 主任务: 补齐 perambulator ne=4、[16,16,16,32] 的 qcu 1/2/4 rank 矩阵（任务书 logs/v20261204194627.txt 方案 A）
- 日志文件: logs/v20261206194536.txt
- 文件大小: 6697 bytes
- 触发原因: 阶段成果
- 关键内容: ne=4 16^3x32 qcu 1/2/4 rank 全 PASS（9.753e-9、306 it），与同配置 QUDA 的 P 相对差三档均 3.878e-10，rank 一致性 2.3e-15~3.1e-15；新增 perambulator_case.py --eigen-range（本批未动用）；主检出既有 4-rank 与 8^3x16 2-rank 数据一并复核
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## mg-default-vs-quda-20261206 - general - 2026-12-06 20:09:47 +0800
- 主任务: QCU-MG 默认配置（outer=ca-gcr）vs QUDA MG 的同 gauge/source 新鲜性能对照
- 日志文件: logs/v20261206200947.txt
- 文件大小: 5090 bytes
- 触发原因: 阶段成果
- 关键内容: 同一 LIME 子体积 gauge/source、c64、8^3x16、tol 1e-6：QCU 默认 MG 6 it / 0.080248 s，QUDA MG 2 it / 0.029369 s；墙钟 2.73x、迭代 3x、单迭代 QCU 快 9%；纠正旧 28-vs-93 非同 gauge 口径；修复 QUDA c64 host dtype 缺陷
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## mg-prod-1632-20261206 - general - 2026-12-06 20:43:08 +0800
- 主任务: 生产场景（16^3x32 真实 LIME 子体积 + stout + t 反周期 + c64）MG 对照；修复 c64 单 rank 融合 Clover 路径丢失边界相位
- 日志文件: logs/v20261206204308.txt
- 文件大小: 8036 bytes
- 触发原因: 阶段成果
- 关键内容: 根因 run_eo_clover 等四处无条件 HopPhase=false（影响公共 Clover dslash、求解器与 null-vector 构建）；已按 hop 符号分派并重建 DCU 库（34/34、sha 0ef08a5c）；修复后生产对照 QCU 默认 MG 13 blocks=52 GCR 方向/3.107 s/6.49e-7 vs QUDA 15 次 CG/0.853 s/5.64e-7：每方向 QCU 仅慢约 5%，墙钟慢 3.64x 来自 3.47x 更多方向；QCU MG 相对自身 fine-only（256 方向/0.605 s）方向减少 4.9x、墙钟慢 5.14x；驱动 iterations 字段对 CA-GCR 是 block+1，须按 C++ 日志换算
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## mg-vcycle-perf-20261206 - general - 2026-12-06 21:13:22 +0800
- 主任务: 排查 CUDA Legacy-MG 的 V-cycle 性能缺陷（生产输入 16^3x32、c64、t 反周期）
- 日志文件: logs/v20261206211322.txt
- 文件大小: 14617 bytes
- 触发原因: 阶段成果
- 关键内容: 生产档 V-cycle 88% 时间在融合粗层求解（52.4 ms/次，默认 cap200/tol1e-2 约 18 次迭代）；cap5 使粗层 12.1 ms、墙钟 3.104→1.226 s（-60%）、残差不变；tol 1e-4/1e-6 分别 6.2/48.6 s；粗层每次从零起算无 warm start；建议生产 --coarse-max-iter 5，knee 与 A-L 全部 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## code-review-fixes-20261206 - general - 2026-12-06 21:32:31 +0800
- 主任务: 三个只读审查子代理（CUDA MG / KUPL / Python 驱动）结果的处理与修复
- 日志文件: logs/v20261206213231.txt
- 文件大小: 6926 bytes
- 触发原因: 阶段成果
- 关键内容: 修复 c64 融合 Clover 相位、NaN 钳位（4 处 + FGMRES 守卫）、cache t_boundary 漏比较、convergence_status dtype、100 槽 set_ptrs、KUPL ABI 长度校验、CUDA API 41 项同步；记录未修高危项（KUPL 分布式 halo、CA-GCR 全算符门、null-builder 重试等）；perambulator t=-1 怀疑经 3.915e-10 实测排除；NaN 修复回归三档逐项一致
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## next-batch-taskbook-20261207 - taskbook - 2026-12-07 01:09:48 +0800
- 主任务: QCU 三端补全与 qcu↔quda 解向量一致性攻坚；MG 构建/粗层加速；四方向边界相位与 stout 生产链
- 日志文件: logs/v20261207.txt
- 文件大小: 16554 bytes
- 触发原因: 任务书
- 关键内容: 取代 2026-12-04 任务书；记录多 rank 设备绑定/LIME 生产链/独立残差修复；L24×64 2 rank 上 QCU BiCGStab 19 it/3.54e-7、QUDA 16 it、QCU qcu-mg CA-GCR 36/32 方向与 QUDA MG 4 it；每方向 77.3 vs 64.8 ms，方向数 32 vs 4 是主因；stencil batch 32 实测 -21% 且资产逐位一致；QCU vs QUDA 解向量 0.731 为硬性阻塞；四方向相位已贯通，stout 生产链与 4 rank 未完成
- 验证: path, size, required sections, conflict markers
- 批次状态: planned

## multirank-mg-peramb-boundary-20261207 - results - 2026-12-07 09:45:22 +0800
- 主任务: 多 rank CUDA MG 真实组态对照与 perambulator 反周期 Clover 边界修复
- 日志文件: logs/v20261207094522.txt
- 文件大小: 10438 bytes
- 触发原因: 阶段成果
- 关键内容: 定位多 rank VMFault 根因为进程-设备绑定并加硬校验；修 worker LIME+HDF5 source 的 _drop_file_cache、分布式 builder 的 LIME SHA 断言、DTK cudaFreeAsync→同步释放；L24×64 t=-1 2 rank 独立真残差 2.71e-7、MG 5.26e-7，4 rank 6.59e-7/5.11e-7，4-rank vs 2-rank 解 5.47e-7，vs QUDA MG 9.95e-7；perambulator Clover 改为周期 U+dslash boundary_phase，P 由历史 8.58e-3 闭合到 1.19e-9（1/2/4 rank 一致，P 均为 1.192e-9，rank 间 ≤8.7e-16；多 rank 需 PYQCU_PROCESS_GRID 与 --grid 匹配）；记录并发会话相位矩阵/两层级调优结果与全部作业资源；四方向相位 t 已闭环，空间 x/y/z 因 QUDA twist 的 parity 表示未对齐仍差 0.204（matvec 0.173，差异只在边界三面），PHASE-1 空间部分保持未闭合
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## strict-deprecate-outer-defaults-20261209 - general - 2026-12-09 04:56:05 +0800
- 主任务: Strict-MG 事实弃用、qcu-mg outer 弃用标记与警告、FGMRES/GCR 命名分离、C++ 端口默认 outer 统一为 FGMRES
- 日志文件: logs/v20261209045605.txt
- 文件大小: 4178 bytes
- 触发原因: 阶段成果
- 关键内容: run_gcr→run_fgmres、GCR-GATE→FGMRES-GATE；CUDA C++ 零字默认 FGMRES|MR|post20，显式 512 为弃用 BiCGStab；探针零字 vs 显式 FGMRES 逐位相同（rel 0.0），512 走旧路径
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## l24-mg-quick-summary-20261209 - general - 2026-12-09 05:22:37 +0800
- 主任务: L24 单卡 KUPL-QCU / CUDA-QCU 的 Legacy-MG 相对本端 BiCGStab 加速复核（子代理超时遗留产物汇总）
- 日志文件: logs/v20261209052237.txt
- 文件大小: 3874 bytes
- 触发原因: 阶段成果
- 关键内容: CUDA MG-L1 无真实加速（0.87–1.15×，跨驱动口径约 0.94×）；KUPL 原生 BiCGStab 10.743 s/19 次，MG-L1 慢约 5%、L2 慢约 43–48%，同样无加速
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## g40-torch-mixed-bistabcg-20261209 - general - 2026-12-09 05:35:54 +0800
- 主任务: G40（Torch 端）真混合精度 qcu-bistabcg：c64 sloppy 递推 + c128 reliable update
- 日志文件: logs/v20261209053554.txt
- 文件大小: 6123 bytes
- 触发原因: 阶段成果
- 关键内容: 8³×16 c128 全 c128 1.3763 s vs 混合 0.7705 s（1.7862×），16³×32 30.1122 s vs 15.0607 s（1.9994×）；真残差 8.25e-9/8.34e-9、解差 9.67e-8/7.66e-8；chunk=50、refreshes=3、近收敛移交 c128 收尾；新增 `torch_mixed_bistabcg.py` 与 `mixed_cross_check.py --torch-solver reliable`；作业 75318733/75319048/75318913（1 node/1 task/≤4 CPU/1 DCU）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## g42-user-docs-production-sample-20261209 - final - 2026-12-09 05:53:46 +0800
- 主任务: G42 用户/开发者文档分层 + 用户指南完整多 rank 生产样例
- 日志文件: logs/v20261209055346.txt
- 文件大小: 15086 bytes
- 触发原因: 任务完成
- 关键内容: README 中英与 RTD en/zh 重写为用户最短路径；新增 `docs/{en,zh}/guide/production.py`（三内核、dtype/device/tol/mass/lat/grid/solver/outer 可调、stout、laplace-eigen、HDF5 输入输出、setup/smear/source/solve/residual/I/O 计时）；torch-qcu CPU 1/2 rank、kupl-qcu 1/2 rank（含 level-1 MG）、cuda-qcu 1 DCU 两次全部 PASS；共享 HDF5 输入三端真残差 9.77e-7 / 5.30e-7 / 2.10e-6，解差 ≤9.34e-6；开发者内容移入 `docs/{en,zh}/dev/`；Sphinx `-W` en/zh 构建通过
- 验证: py_compile、zh script run、sphinx-build -W、docs_examples ok=10/skipped=2/failed=0、作业 75318957/75319297/75319472/75319870/75319879 PASS
- 原始作业日志: logs/v202612090539.txt…v202612090551.txt（6 个）、logs/v20261209060905.txt、logs/v20261209060931.txt
- 批次状态: complete
## g40-cuda-mixed-bistabcg-20261209 - general - 2026-12-09 06:04:18 +0800
- 主任务: G40（CUDA/DCU 端）Clover BiCGStab 真混合精度：c64 Krylov + c128 解/真残差/reliable update
- 日志文件: logs/v20261209060418.txt
- 文件大小: 12589 bytes
- 触发原因: 阶段成果
- 关键内容: L24 24³×64 真实 LIME/stout/t 反周期/atol 1e-9：full c128 914 次/13.083 s vs mixed 856 c64+238 c128 polish/9.763 s，median 比值 0.746×（1.34× 加速），真残差 4.31e-10，解差 3.64e-8；原生迭代数 1094>914（+19.7%，如实记录）；8³×16 c128 解差 6.12e-9、真残差 1.25e-9、迭代 24=24，但 8³ 墙钟 1.94×（镜像建立不可摊销）；默认 c64 tier-0 回归 3/3 PASS；`libqcu.so` sha256 0507b1fe…；作业 75319609/75319626/75319657/75319846（1 node/4 CPU/1 DCU）
- 验证: pyqcu.test 3/3 PASS、独立 torch 全算符真残差、`git diff --check`、作业 Elapsed 合计约 385 s
- 批次状态: in-progress
## g40-kupl-mixed-20261209 - general - 2026-12-09 06:17 +0800
- 主任务: G40（KUPL 端）原生 Clover BiCGStab 真混合精度：c64 Krylov + c128 解/reliable update
- 日志文件: logs/v202612090617.txt
- 文件大小: 14802 bytes
- 触发原因: 阶段成果
- 关键内容: L24 24³×64 真实 LIME/c128/atol 1e-9：full 42.080 s/31 次 vs mixed 31.795 s/31 次 = 0.756×（1.32×），delta=0.01 为 28.911 s = 0.687×；真残差 4.10e-11/6.08e-11，解差 9.55e-11；8³×16 解差 ≤5.3e-10、迭代 60/60、63/63；开关 `KUPL_CLOVER_MIXED=1`，ABI 未改；库 sha256 946b04f3…；作业 75319643（1 node/1 task/4 CPU，Elapsed 15:21）、75319639/75320172 收尾
- 验证: 独立真残差、pyqcu.test kupl/solve/bistabcg PASS、C++ 单 rank 两精度 PASS、相位驱动修正
- 批次状态: in-progress
## g40-g41-three-backend-four-end-20261209 - general - 2026-12-09 06:21:44 +0800
- 主任务: G40 三端汇总 + G41 同一 8³×16 gauge/source 的 cuda/torch/kupl/quda 四端矩阵
- 日志文件: logs/v20261209062144.txt
- 文件大小: 7919 bytes
- 触发原因: 阶段成果
- 关键内容: Torch 16³×32 2.189×（13.761 vs 30.118 s，81 vs 78 次），CUDA L24 0.746×（9.763 vs 13.083 s，原生 1094>914 如实记录），KUPL L24 0.756×（31.795 vs 42.080 s，31=31 次）；四端解残差 9.25e-9/6.23e-9/3.08e-10/7.43e-9，迭代 75/48/41/34，相对 QUDA 解差最大 8.235e-8，G41 PASS；QUDA 自旋基 V 变换（未变换 0.62 是假阴性）；pyqcu.test compare solve 6/6 PASS
- 验证: 同一独立 c128 Torch 算符重算残差、`g41_cross_check.py`、`pyqcu.test --backend compare --only solve`、作业 75319625/75319639/75319880/75320245
- 批次状态: in-progress
## g42-mrhs-user-guide-20261209 - general - 2026-12-09 06:41:33 +0800
- 主任务: G42 补全：用户指南加入 MRHS 完整程序与 shared-setup vs sequential 对照
- 日志文件: logs/v20261209064133.txt
- 文件大小: 4462 bytes
- 触发原因: 阶段成果
- 关键内容: `docs/{en,zh}/guide/mrhs.py` + usage/README/docs AGENTS；KUPL 8³×16 c128 B=4 shared 3.331 s vs sequential 3.773 s（1.133×，逐 RHS 残差 2.7e-8…7.2e-8），Torch 67.900 vs 68.222 s（1.005×），CUDA 4³×8 c64 0.285 vs 0.202 s（0.711×，小尺寸 setup 主导）；中英文脚本实跑 PASS，Sphinx -W 双语通过
- 验证: 独立 Torch 算符逐 RHS 残差、shared/sequential 解差 8.55e-16/0.0、py_compile、sphinx-build -W、作业 75320650/75320694/75320730/75320873/75320896
- 批次状态: in-progress
## final-ten-round-review-20261209 - general - 2026-12-09 06:58:40 +0800
- 主任务: G40/G41/G42 十轮发布前复查
- 日志文件: logs/v20261209065840.txt
- 文件大小: 6287 bytes
- 触发原因: 复查
- 关键内容: 十轮复查：快速门 31/31 PASS、四端 G41 最大解差 8.235e-8、Sphinx -W 双语通过、form/大文件闸门通过；披露 CUDA 迭代 +19.7%、G25 正式 2 rank 在 applyInitQcu 挂起、L48 未重跑
- 验证: quick 75321032（427.9 s）、G41 cross-4end.json、sphinx-en/zh、form-audit、large-files
- 批次状态: in-progress
## release-0.1.27-20261209 - general - 2026-12-09 07:14:14 +0800
- 主任务: PyQCU 0.1.27 发布准备：版本、sdist、离线发布门、标签与推送
- 日志文件: logs/v20261209071414.txt
- 文件大小: 4783 bytes
- 触发原因: 阶段成果
- 关键内容: 版本 0.1.27；sdist 1,313,321 B sha256 9ab81179…；release_check --offline 16/16 PASS；PyPI 0.1.27 已上传（用户显式确认边界），PyPI JSON/simple 与 RTD en/zh 0.1.27 均 PASS；在线门 22/23（仅登录节点 docs examples MPI 环境失败，计算节点 10/2/0 PASS）；commits 5d9f5231/c05677f7/de9bfead/a8bdf5cc 与 stab68/stab68_1 已双远端推送
- 验证: release_check 16/16、twine PASSED、docs examples ok=10/skipped=2/failed=0、sphinx -W 双语
- 批次状态: in-progress
## g25-formal-2rank-diagnosis-20261209 - general - 2026-12-09 14:54:33 +0800
- 主任务: G25 正式 KUPL 2 rank 求解用例挂起诊断
- 日志文件: logs/v20261209145433.txt
- 文件大小: 4175 bytes
- 触发原因: 阶段成果
- 关键内容: G25 正式 KUPL 多 rank 挂起根因为 `_build_source` random 源误用 rank-local 紧凑形状，rank>0 空切后 ValueError；改为全局形状后 **2 rank/4 rank 均 PASS**（24 次、3.98e-07，55.69 s/5.42 s），G25 闭环
- 验证: 作业 75320936/75321310/75341004/75341163/75341228，队列已清空
- 批次状态: in-progress
## release-0.1.28-20261209 - general - 2026-12-09 15:33:18 +0800
- 主任务: PyQCU 0.1.28 发布：G25 KUPL 正式多 rank 修复
- 日志文件: logs/v20261209153318.txt
- 文件大小: 2874 bytes
- 触发原因: 阶段成果
- 关键内容: G25 根因 `_build_source` 随机源局部形状，修复后 2 rank/4 rank 均 PASS（24 次/3.98e-07）；0.1.28 sdist 1,313,412 B sha256 53ddb83c…，release_check 16/16；PyPI 0.1.28 与 RTD en/zh 0.1.28 已确认；commits 0fcd822c/d61e1947、stab68_2 双远端
- 验证: release gate 75342674、G25 75342063/75342199、PyPI JSON、RTD 页面
- 批次状态: in-progress
## l32-production-regress-20261209 - general - 2026-12-09 15:39:40 +0800
- 主任务: 0.1.28 树上 L32 32³×64 c128 4 rank CUDA/DCU 生产回归
- 日志文件: logs/v20261209153940.txt
- 文件大小: 1872 bytes
- 触发原因: 阶段成果
- 关键内容: L32 c128 4 rank PASS，solve 49.5114 s，独立真残差 8.0237e-10，与历史 49.54 s/8.0237e-10 一致；证明 0.1.28 的 G25 修复未回归 CUDA 生产路径；L48 仍未重跑
- 验证: 作业 75342937（1 node/4 tasks/8 CPU/4 DCU，Elapsed 2:22）
- 批次状态: in-progress
## tools-conversion-true-mg-20261209 - general - 2026-12-09 16:14:20 +0800
- 主任务: pyqcu.tools 独立 HDF5/LIME/NPY/NPZ 转换（gauge/source/dest/laplace-eigen）与三内核 level>=2 真 MG 文档
- 日志文件: logs/v20261209161420.txt
- 文件大小: 4235 bytes
- 触发原因: 阶段成果
- 关键内容: 新增 `_convert.py`/`_lime.py`/CLI 与往返测试（全部 maxabs=0.0）；RTD conversion/true_mg 双语页；Torch 4³×8 level2 68 次/1.843 s/1.09e-6、KUPL 8³×16 c128 level2 setup 21.45 s/solve 6.16 s/9.83e-7、CUDA 同格点 level2 0.0916 s/3.16e-8；0.1.29 sdist 1,321,441 B，release gate 16/16；PyPI/RTD 0.1.29 已发布
- 验证: test_convert PASS、docs examples ok=12/skipped=6/failed=0、Sphinx -W、作业 75343612/75343693/75343763/75343807/75343837/75344330
- 批次状态: in-progress
## taskbook-20261209-final - general - 2026-12-09 16:38
- 主任务: 2026-12-09 任务书最终整理：G40–G42、转换/真 MG、G25/L32、L48 放弃、剩余 G16
- 日志文件: logs/v20261209.txt
- 文件大小: 150759 bytes
- 触发原因: 阶段成果
- 关键内容: §2.0 结项总览、§5 当前执行状态、§13 当前状态与 §14 最终交付摘要已同步到 0.1.29；G40 三端、G41 四端、G42 文档/MRHS、转换工具、真 MG、G25、L32 全部闭环；L48 按用户指示放弃；仅 G16 剩余
- 验证: 0.1.29 PyPI/RTD、release gate 16/16、quick 31/31、G41 8.235e-8、G25 2/4 rank、L32 8.0237e-10
- 批次状态: final
## g16-stout-mpi-formal-port-20261209 - general - 2026-12-09 17:00:21 +0800
- 主任务: G16 多 rank stout 正式端口用例
- 日志文件: logs/v20261209170021.txt
- 文件大小: 3189 bytes
- 触发原因: 阶段成果
- 关键内容: 新增 tier-1 `cuda/smear/stout-mpi` 与 `run_smear_stout_mpi`；2 rank（1,1,1,2）PASS 9.29e-8，4 rank（2,1,1,2）PASS 9.22e-8；tier0 仍 31 例；G16 仅剩 C++ kernel 直接读 ghost
- 验证: 作业 75345928/75346084、`--quick --list` 31 行、`--tier all --list` 32 行
- 批次状态: in-progress
## g16-stout-native-halo-20261209 - general - 2026-12-09 18:59:06 +0800
- 主任务: G16 收尾：CUDA stout C++ kernel 直接读 rank halo（不再用 padded patch）
- 日志文件: logs/v20261209185906.txt
- 文件大小: 11758 bytes
- 触发原因: 阶段成果
- 关键内容: plan -1 多 rank 分配 halo/stream、raw neighbour + stout_load_at、Python 原生多 rank 入口；8 组 2/4 rank × c64/c128 × nstep 1/2 中 native 与 ghost 逐位 0.0、vs torch 1.7e-16–1.3e-7；补 y/四角 grid 后四个面与六个角全部覆盖；最终库 sha256 5dca3727…；弃用用例默认关闭（`--include-deprecated`），30 例快速门 30/30、弃用用例开启路径 PASS
- 验证: 作业 75350506/75350571/75350610/75351218/75351485/75352063/75352437/75352555，`git diff --check`、form/大文件闸门
- 批次状态: in-progress
## release-0.1.30-20261209 - release - 2026-12-09 20:38:28 +0800
- 主任务: 发布 pyqcu 0.1.30（G16 stout 原生 halo + 弃用默认关闭）到 PyPI/RTD 并推送三端
- 日志文件: logs/v20261209203828.txt
- 文件大小: 4253 bytes
- 触发原因: 发布
- 关键内容: sdist 1,326,555 B sha256 6fe11662…；release_check --offline 16/16 PASS（docs ok=12/skip=6/fail=0，Sphinx en/zh exit=0）；PyPI 2026-12-09T12:33:39Z；main f85b3a65 三端同 hash；标签 stab69
- 验证: 作业 75353557/75352437/75352555；PyPI JSON/simple；GitHub API
- 批次状态: complete
## taskbook-20261210-l64-nsls - taskbook - 2026-12-10
- 主任务: 下一大阶段预任务书：真实鲲鹏 NSLS 环境 L64（64³×128）真实生产实测
- 日志文件: logs/v20261210.txt
- 文件大小: 17978 bytes
- 触发原因: 任务书
- 关键内容: 继承全部长期目标；环境以 skills/pyqcu-env-nsls 为准（592 nproc、16×38 CPU NUMA、16×4 GiB HBM、565 GiB、无 GPU、dsub single 模型、41 符号）；L64 体积预算（c128 规范场 18 GiB、Clover 项+逆约 144 GiB、场 6 GiB/个）；真实 LIME 身份/传输、32 rank 主结果、rank/HBM/多节点扩展、独立真残差 ≤1e-9、十轮复查与 docs/skills 回写；含风险、纪律与验收 DoD
- 验证: 引用 skills/pyqcu-env-nsls 的实测基线与陷阱 1–24；未产生新实测数字（预任务书）
- 批次状态: planned
## l64-nsls-p0p1 - stage - 2026-12-09 23:08:51 +0800
- 主任务: PyQCU L64 NSLS 真实生产实测（P0/P1）
- 日志文件: logs/v202612092308.txt
- 文件大小: 3837 bytes
- 触发原因: 阶段成果
- 关键内容: P0/P1 完成：环境、构建、自检、绑定、L64 身份、L32 全链与 LIME 直读逐位一致；MPI h5py 构建中。
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## l24-iteration-surge-20261210 - general - 2026-12-11 00:18:49 +0800
- 主任务: 任务 0：AC9R 生产场景 L24 的 BiCGStab / MG 迭代激增重现（cuda-qcu 主体 + QUDA 对照）
- 日志文件: logs/v20261211001849.txt
- 文件大小: 4384 bytes
- 触发原因: 阶段成果
- 关键内容: λ 与 NSLS 逐位一致；cuda-qcu BiCGStab 914 it / QUDA 818 it（激增重现）；cuda-qcu Legacy-MG 生产 L24 不可用（驱动缺陷已修，builder Galerkin 自检 4.8）；QUDA MG 1 卡 c64/nvec6 304 it、4 卡收敛 c64 地板
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## l24-mg-quda-port-20261212 - general - 2026-12-11 14:42:45 +0800
- 主任务: QUDA c128 MG 路线解析与 QCU Legacy-MG 迁移（AC9R cuda-qcu）
- 日志文件: logs/v202612111442.txt
- 文件大小: 22010 bytes
- 触发原因: 阶段成果
- 关键内容: QUDA c128 MG 的 nvec/9-block Galerkin 结构与 S 版 33 块差异；迁移清单与验收门（Galerkin/Gram 自检、L24 生产口径）
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## quda-port-tune-20261212 - general - 2026-12-12 01:12:51 +0800
- 主任务: QUDA-port 后的 L24 tune（c128 MG、E 与 mu 扫描）
- 日志文件: logs/v202612120112.txt
- 文件大小: 34096 bytes
- 触发原因: 阶段成果
- 关键内容: c128 MG E12/E16/E20 与 mu/grid 扫描；确定 E20/grid4 + mixed c64 + fine64 方向
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## s-version-vcycle-setup-20261212 - general - 2026-12-12 04:06:58 +0800
- 主任务: S 版 V-cycle（第一）与 setup（第二）加速，10× 口径与差距分析
- 日志文件: logs/v202612120024.txt
- 文件大小: 65858 bytes
- 触发原因: 阶段成果
- 关键内容: 10× 验收口径（BiCGStab 13.434 s → 目标 1.34 s）；R3 地址外提/split/lb、S2 stat/prefetch、c64 cache；结构性约束（coarse_solve 8.87 s + 其余 4.44 s）
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## mg-phase-book-20261212 - general - 2026-12-12 08:07:50 +0800
- 主任务: L24 MG 阶段任务书：R3/M1/S2、方向 1/2、P1–P6 多源生产
- 日志文件: logs/v202612120330.txt
- 文件大小: 54583 bytes
- 触发原因: 阶段成果
- 关键内容: 交付基线与最佳 set（3.82 s/4.69e-10）；P1 MRHS 4 源 15.4 s/5.0–6.3e-10；P2 持久 V-cycle ABI（1.08e-3 残差比）与块 BiCGStab 发散负结果；P3 吸收、P4–P6 顺延；资源台账与收尾计划
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## mg-umbrella-20261212 - general - 2026-12-12 08:06:45 +0800
- 主任务: PyQCU MG 总任务书（QUDA 迁移 → S 版生产 → 多源批量化）
- 日志文件: logs/v20261212.txt
- 文件大小: 39718 bytes
- 触发原因: 阶段成果
- 关键内容: 10× 目标与口径微调（可含 P1–P6 增益）；当前 3.5×；P1 已交付、P2 负结果回退 MRHS、P3–P6 顺延；收尾三步已执行（stab70 / PyPI 0.1.31）
- 验证: path, size, required sections, conflict markers
- 批次状态: archived-by-tag
## phase-v20261213 - general - 2026-12-12 20:5x +0800
- 主任务: CUDA-QCU-MG × QUDA 生产 L24 正确性比对；L32/L48 性能与 levels=3 增益；KUPL-QCU 同步
- 日志文件: logs/v20261213.txt
- 文件大小: 9000 bytes
- 触发原因: 用户新阶段指示（2026-12-12 20:5x）
- 关键内容: 三项主线任务（按序）：1) 与 QUDA 的生产 L24 逐配置正确性比对；2) L32/L48 生产性能与最佳配置规律、levels=3+ 增益；3) KUPL 同步（AC9R CPU 弱，生产 L24 用小非物理格子做算法验证）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kunshan-pyquda-pyqcu-benchmark - final - 2026-12-14 23:55:41 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 真实生产性能对照（最佳配置、混合精度、MG/in-run）
- 日志文件: logs/v2026121423.txt
- 文件大小: 15227 bytes
- 触发原因: 任务完成
- 关键内容: L24/L32 4-rank 主表、1-rank/4-rank 混合精度 G40/QUDA sloppy、two-stage in-run、standalone c64 严格门 FAIL；CPU 0 绑定与入口更正
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kunshan-pyquda-pyqcu-benchmark - general - 2026-12-15 01:46:26 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 真实生产性能对照（补全最佳 MG、迭代数、tune、stout/source 矩阵）
- 日志文件: logs/v20261215014627.txt
- 文件大小: 4444 bytes
- 触发原因: 一般记录
- 关键内容: 最佳 MG 层级更正与 pyqcu.tools.tune 接入、每解迭代字段、stout-already-applied、wall/laplace-eigen/stout 输入与 L48 源准备、作业队列状态
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kunshan-pyquda-pyqcu-benchmark - general - 2026-12-15 01:59:42 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 真实生产性能对照（满血 QUDA 构建经验入 skill、冒烟、矩阵修复）
- 日志文件: logs/v20261215015942.txt
- 文件大小: 5345 bytes
- 触发原因: 一般记录
- 关键内容: 满血 QUDA/DCU 构建树记录入 references/quda-dcu-full-build.md（DTK 25.04.4、gfx906、precision 14、MG nvec 6/24/32、3 补丁、double-MG 边界）；tune/迭代/stout 冒烟 PASS；矩阵 bash 4.2 空数组修复并重提
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kunshan-pyquda-pyqcu-benchmark - final - 2026-12-15 05:09:15 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 真实生产性能对比（最佳配置、6 格 stout×源矩阵、ABBA、1/2/4-rank、L48 grid214、混合精度与 MG tune）
- 日志文件: logs/v2026121505.txt
- 文件大小: 12662 bytes
- 触发原因: 任务完成
- 关键内容: 完成 L24/L32/L48 最佳配置与 MG/ABBA/2-rank 对照、stout×3 源矩阵；修 in-run MG 几何、LIME gather、Clover/OOM/stream-sync/batch-size 缺陷；结果入任务书与 skill
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kunshan-pyquda-pyqcu-benchmark - general - 2026-12-15 14:34:58 +0800
- 主任务: 汇总全部昆山实测数据为 docs/*-xlsx.md 并同步任务书/文档/代码注释/skills/日志
- 日志文件: logs/v20261215143458.txt
- 文件大小: 4997 bytes
- 触发原因: 一般记录
- 关键内容: 生成 26 工作表实测数据工作簿（203 run 行、330 tune 候选、35 setup 分项、50 sacct 台账），同步任务书/文档索引/技能与代码注释
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## kunshan-pyquda-pyqcu-benchmark - final - 2026-12-15 20:15:16 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 真实生产性能与解向量级验收（canonical 解逐点比对、自旋基更正、磁盘迁移、文档/技能/日志同步）
- 日志文件: logs/v2026121520.txt
- 文件大小: 11287 bytes
- 触发原因: 任务完成
- 关键内容: 解向量验收 99/103 候选对达标、best 对 36/36 PASS；L48 bicg/mg 分组完成；磁盘迁移 17.4 GB 至 ~/tmp；任务书/工作簿 28 表/skills/日志同步
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## kunshan-pyquda-pyqcu-benchmark - taskbook - 2026-12-15 20:15:16 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 当日任务书与监控器任务书快照（含解向量验收、自旋基、MG 结论、磁盘迁移、作业资源、混合精度补测与统一脚本收尾）
- 日志文件: logs/kunshan-v20261215.txt
- 文件大小: 22337 bytes
- 触发原因: 任务书与监控器任务书更新（严重测试bug I31 更正）
- 关键内容: 解向量验收 99/103、best 36/36；严重测试bug I31 更正：Legacy-MG run_mixed/mg_best_c128 不是 Clover BiCGStab；28 表仅真正 G40 Clover BiCGStab（Kunshan L24 r1）+ 5 行 实测缺口,待补齐；不重测；工作簿 29 表/691 表头批注/864 总批注；任务书/文档/skills/测试代码同步
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## kunshan-pyquda-pyqcu-benchmark - final - 2026-12-16 00:42:39 +0800
- 主任务: 昆山超算 PyQCU vs PyQUDA/QUDA 收尾：多 rank 混合精度 BiCGStab 补测（L24/L32 r2、L24 r4 暂时放弃）、统一 I/O 求解脚本、真实 xlsx 工作簿与全部文档/日志/技能同步
- 日志文件: logs/v2026121600.txt
- 文件大小: 10857 bytes
- 触发原因: 任务完成
- 关键内容: L24/L32 r2 混合精度补测 PASS（0.6948 s/26 it、1.3594 s/24 it）；L24 r4 排队取消标记暂时放弃；新增 quda_bicg/qcu_bicg/qcu_mg+unified_solver_common；xlsx 28 表（205 run/71 台账/648 表头批注/820 总批注）与任务书/技能同步；form PASS、docs 仅 9 项既有 finding；队列为空
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## kunshan-pyquda-pyqcu-benchmark - final - 2026-12-16 02:57:09 +0800
- 主任务: 补齐最终 xlsx 中 QCU 混合精度 BiCGStab 全部实测实例与同实例性能对照
- 日志文件: logs/v2026121602.txt
- 文件大小: 7756 bytes
- 触发原因: 任务完成（严重测试bug I31 更正）
- 关键内容: 严重测试bug I31：旧 28 表把 Legacy-MG run_mixed()/mg_best_c128/bicg_c128_mixed_mg 误当 QCU 混合精度 BiCGStab；已改为仅 standalone G40 Clover BiCGStab 同实例对照（Kunshan 仅 L24 r1）+ 5 行 实测缺口,待补齐（不重测）；bench 配置更名 mg_mixed_hierarchy；脚本/生成器/C++ 注释/文档/skills/任务书同步；AC9R 多 rank G40 实测为 KUPL job 75320465；工作簿 29 表/691 表头批注/864 总批注；验证通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## phase-v20261216 - taskbook - 2026-12-16
- 主任务: 任务书 v20261216（真混合精度 BiCGStab、满血 QUDA、RTD 示例、0.1.34 发布、stab73-bug48 实测补齐与 cuda-qcu vs 满血 QUDA 超越优化 §0.6）
- 日志文件: logs/v20261216.txt
- 文件大小: 55726 bytes
- 触发原因: 任务书
- 关键内容: §0.1–§0.4、§0.6 全部完成；三次 AC9R 严重实测错误纠正（v3 in-run null-basis alias bug 修复、库 3424ac3a）与 NSLS 合并指针；当前 HEAD/库 hash/待办
- 验证: 见正文各证据日志
- 批次状态: in-progress (active taskbook)
## ac9r-full-quda-compare - final - 2026-12-16 19:52:16 +0800
- 主任务: AC9R stub73-bug48 5 场景 cuda-qcu vs 满血 QUDA 对照 + cuda-qcu 优化后全胜
- 日志文件: logs/v202612161952.txt
- 文件大小: 19301 bytes
- 触发原因: 阶段成果
- 关键内容: 5 场景 c128 full/mixed/c64 同口径全胜（full 1.04–1.61×、mixed 1.04–1.09×、c64 1.09–1.16×）；满血 QUDA sha 0ef07a60；MG c64 快 1.28×、c128 仍落后
- 验证: 独立真残差 PASS
- 批次状态: complete
## ac9r-mg-rawpoint - stage - 2026-12-16 20:56:00 +0800
- 主任务: AC9R raw point Legacy-MG 对照与 c128 MG 参数扫描
- 日志文件: logs/v202612162056.txt
- 文件大小: 12257 bytes
- 触发原因: 阶段成果
- 关键内容: 满血 QUDA MG n6 post8 三档；cuda-qcu Legacy-MG 最优参数扫描（初版结论后被 12-17 三次纠正替代）
- 验证: 如实保留
- 批次状态: complete
## ac9r-mg-tune5 - stage - 2026-12-16 21:22:00 +0800
- 主任务: Legacy-MG 参数精调（sweep5–7 + 三档最优配置）
- 日志文件: logs/v202612162122.txt
- 文件大小: 5438 bytes
- 触发原因: 阶段成果
- 关键内容: coarse-max-iter 1 + E12 等精调；MG c64 全面快于 QUDA、c128 仍落后 1.11–1.28×（后续被 v3 纠正）
- 验证: PASS
- 批次状态: complete
## ac9r-halo-overlap - final - 2026-12-16 22:10:00 +0800
- 主任务: 多 rank halo staging copy-stream 重叠优化（lattice_wilson_dslash.h）
- 日志文件: logs/v202612162210.txt
- 文件大小: 7909 bytes
- 触发原因: 阶段成果
- 关键内容: 迭代/真残差逐位不变；standalone 15/15 快于满血 QUDA（full 1.03–1.78×）；库 5e13ac8e；quick gate 30/30
- 验证: quick gate 30/30
- 批次状态: complete
## ac9r-followup-mempool - final - 2026-12-16 23:30:00 +0800
- 主任务: AC9R 后续优化尝试与内存池评估（均回退/未实施）
- 日志文件: logs/v202612162330.txt
- 文件大小: 13822 bytes
- 触发原因: 阶段成果
- 关键内容: 多 rank dslash+Clover epilogue 融合、MG fine Clover compact、BiCGStab 停止前残差核验均回退；cudaMemPool 探针收益 <0.5%；基线库 5e13ac8e 不变
- 验证: quick gate / 回归
- 批次状态: complete
## ac9r-mg-smallE - stage - 2026-12-17 00:57:00 +0800
- 主任务: AC9R Legacy-MG 小 E 参数优化（L24/L32；L48 维持 E12）+ L48 负结果
- 日志文件: logs/v202612170057.txt
- 文件大小: 10419 bytes
- 触发原因: 阶段成果
- 关键内容: L24/L32 小 E 使 solve/setup 大降；L48 仅 E12 保持 4 it，其余负结果
- 验证: PASS
- 批次状态: complete
## ac9r-odd-schur-default - stage - 2026-12-17 01:54:00 +0800
- 主任务: AC9R standalone L48 full c128 预条件默认优化（大格点双精度 full 默认对称 odd-Schur，f9d5d437）
- 日志文件: logs/v202612170154.txt
- 文件大小: 6919 bytes
- 触发原因: 阶段成果
- 关键内容: lat_4dim>=600000 && double && 非 mixed && EVEN 未设时默认 even_pc_=false；L48 r8 full 23 it/1.22428 s；库 d48247b2
- 验证: quick gate 30/30
- 批次状态: complete
## ac9r-6cell-matrix - stage - 2026-12-17 03:20:00 +0800
- 主任务: AC9R 6-cell matrix（raw/stout × point/wall/laplace-eigen）
- 日志文件: logs/v202612170320.txt
- 文件大小: 18715 bytes
- 触发原因: 阶段成果
- 关键内容: 旧 MG 用 small-E 固定配置、QUDA tune-off（第一次严重错误，已作废并加警示）
- 验证: 历史保留
- 批次状态: superseded
## ac9r-compare-xlsx - stage - 2026-12-17 03:43:00 +0800
- 主任务: AC9R latest / Kunshan stab74 / merged comparison xlsx 交付
- 日志文件: logs/v202612170343.txt
- 文件大小: 7249 bytes
- 触发原因: 阶段成果
- 关键内容: 三份对比工作簿交付；数据后经 v3 刷新
- 验证: 见正文
- 批次状态: complete
## release-0.1.35 - final - 2026-12-17 04:09:00 +0800
- 主任务: PyQCU 0.1.35 发布台账（全库复检 + PyPI + tag stab77 + 双远端/RTD）
- 日志文件: logs/v202612170409.txt
- 文件大小: 9720 bytes
- 触发原因: 发布
- 关键内容: sdist 1,430,953 B sha256 e440f491…；PyPI 2026-12-16T20:04:49Z；release_check 16/16、quick 30/30、在线探针 7/7；tag stab77
- 验证: release gate / quick / PyPI / RTD
- 批次状态: complete
## ac9r-aligned-v1 - stage - 2026-12-17 06:15:00 +0800
- 主任务: AC9R 对齐 stab74-Kunshan 最佳配置 + 满血 tuned QUDA 重测（第一次严重错误纠正）
- 日志文件: logs/v202612170615.txt
- 文件大小: 27033 bytes
- 触发原因: 阶段成果
- 关键内容: 对齐 mg_best E20/tune-solver 与 QUDA tuning ON；旧 6 格矩阵 small-E/tune-off 作废；aligned v1 数据后被第二次纠正作废
- 验证: 见正文
- 批次状态: superseded
## ac9r-aligned-v2 - stage - 2026-12-17 09:59:00 +0800
- 主任务: AC9R 纠正后 aligned 重测（max_iter 5000、具体配置、剔除 smallE、真残差+真迭代）
- 日志文件: logs/v202612170959.txt
- 文件大小: 15930 bytes
- 触发原因: 阶段成果
- 关键内容: 四项严重问题纠正；v2 qcu MG 行后被第三次纠正（alias bug）作废；standalone/QUDA 行仍有效
- 验证: 见正文
- 批次状态: superseded
## ac9r-aligned-v3-correction - final - 2026-12-17 20:50:00 +0800
- 主任务: AC9R 第三次严重实测错误纠正（in-run MG null-basis alias bug）与 v3 重测
- 日志文件: logs/v202612172050.txt
- 文件大小: 18252 bytes
- 触发原因: 阶段成果
- 关键内容: 根因/修复（SYMMETRIC=0/EVEN=0、alias fail-closed、null_vector_seconds 修复）、新库 3424ac3a、quick 30/30、130 行 v3 重测（L24 stout_laplace c128 1.6938 s/47 it mu8；L32 4.05/3.51/4.27 s c128；L48 0.85/2.28 s）、工作簿/文档/skills/注释同步、防再犯规则
- 验证: quick 30/30；审计 PASS
- 批次状态: complete
## nsls-kupl-0.1.35 - taskbook - 2026-12-17
- 主任务: NSLS 鲲鹏 KUPL-QCU 0.1.35 生产实测（L24/L32/L48/L64，最佳配置）
- 日志文件: logs/nsls-v20261217.txt
- 文件大小: 41162 bytes
- 触发原因: 任务书（远程用户指示）
- 关键内容: 严格 HBM/独占/大页/预绑定/输入对齐纠错；L24 生产 stout1+random seed42 MG 12.6279 s vs BiCGStab 51.1406/60.3204 s = 4.050×/4.777×（参考 5.813×）；§8 严重错误警告；docs/kupl_kunpeng_guide §12.4 与 skills 同步
- 验证: 独立真残差 PASS
- 批次状态: in-progress
## recent-changes-anti-misjudgment-20261218 - final - 2026-12-18
- 主任务: 整理 2026-12-16～18 全部近期改动，汇总三次 AC9R 严重实测错误与 NSLS 纠错，落点防再犯规则
- 日志文件: logs/v20261218.txt
- 文件大小: 9031 bytes
- 触发原因: 用户指示（整理近期改动、更新 docs/logs/skills/代码注释、避免错误与漏判误判及忽略现成经验）
- 关键内容: 121 提交主题总览；AGENTS.md 新增「测量结论纪律」；skills pyqcu-kupl 头部警示与 pyqcu-benchmark 跨平台防误判清单；benchmark_kupl_lime_mpi.py NSLS 警告；logs/AGENTS.md 补近期日志索引；任务书指针；merge/form 修复记录
- 验证: 见正文
- 批次状态: complete
## tune-autotune-0.2.0 - final - 2026-12-18 05:10:00 +0800
- 主任务: PyQCU 0.2.0 求解器自动调优（solver_tune 三端求解器×grid×block/threads）、CUDA 运行时 block-size、KUPL MG 迭代 getter 与验证
- 日志文件: logs/v202612180430.txt
- 文件大小: 31747 bytes
- 触发原因: 用户指示（tune 功能三端生产化、参考stab74-test50/PyQCD einsum、实测通过后更新全库并发布 0.2.0）
- 关键内容: runtime PYQCU_CUDA_BLOCK_SIZE；pyqcu.tools.tune timeout/min_wall/profile-record CSV；solver_tune 自动合法 grid×预设×block/threads 与发布门；KUPL MG set_iterations；L24 bug50 对齐 winner mg_mu6/bs256 1.6711 s/53 it 与 MU8 47 it 一致；smoke/cache/KUPL 验证；发布 0.2.0 准备
- 验证: pytest 27+49/35/14/12/25/7/2 passed；docs audit PASS 77/47；form PASS；release_check 16/16；L24/cache 实测
- 批次状态: complete
## production-facades-quda-l24-20261220 - final - 2026-12-20
- 主任务: 顶层四段式生产门面（mrhs/matvec/laplace_matvec/laplace_eigen/stout_smear）、生产辅助函数与三种 perambulator/12SC 区分、KUPL applyCloverDiracQcu 薄 ABI、QUDA 正确性对照与 L24 生产实测、refer/sush & refer/huzc 平替实例
- 日志文件: logs/v20261220.txt
- 触发原因: 用户指示（完成门面/helper/KUPL ABI/对照/L24 实测，整理文档日志注释 skills 并更新监控器任务书；十轮复查后发布 PyPI/RTD/push~tag）
- 关键内容: lazy root 私有模块防覆盖；5 个四段式门面 + 87 根生产辅助函数；KUPL 42 符号薄 ABI；CUDA clover 尾部边界 guard 修复；QUDA 8³×16 c128 对照全 PASS；4-rank 综合门（76190161/76190967）全 PASS；L24x64 真 LIME CUDA 生产实测 PASS（作业 76190548，stout 0.0963 s/matvec 0.01338 s/laplace 0.000932 s vs torch 1.45e-16/eigen λ 0.41285448 residual 8.08e-6）；Torch L24 mrhs 首源 1139.9 s/4.82e-9 按机时指示取消；benchmark 76190534 全 PASS；0.3.0 sdist 59991703… 已发 PyPI/RTD 并推送 GitLab/Gitee/GitHub
- 验证: 42 passed/2 skipped + KUPL 12 passed；4-rank 27 行全 PASS；QUDA comparison PASS；benchmark 13 行 PASS；release_check offline 16/16；十轮复查；0.3.0 PyPI/RTD 在线验证；tag stab79
- 批次状态: complete

## release-v0.3.1-20261220 - final - 2026-12-20 18:06:00 +0800
- 主任务: PyQCU 0.3.1 正式发布、根快捷示例文档与三端同步、代码注释英文规范、十轮/终极细查、多 rank/跨节点与 QUDA 对照验证
- 日志文件: logs/v20261220.txt
- 文件大小: 56964 bytes
- 触发原因: 用户指示（补齐 Torch/原生缺口、用户文档根快捷示例、语言规范、[PASS-v20261220] 终极审计，持续到北京时间 2026-12-20 18:00 后正式发布）
- 关键内容: release commit c61b1db5（280 files）；根 pyqcu.mrhs Torch parity cache/FGMRES(10)+MR 与 native levels=1 mixed；用户文档全部根快捷示例；QUDA 24/24、quick 30/30、离线 16/16、在线 23/23、4-rank 与 2 节点 8-rank 终态复跑 PASS；PyPI 0.3.1 sdist 1,568,566 B sha256 ae889dd2…；RTD en/zh 0.3.1；tag stab80
- 验证: release_check --online 23/23；联网 PyPI/RTD；多 rank/跨节点作业 76213801/76214482；squeue 空
- 最终标签: stab80（tag object 54ee98a6…，peeled commit 577ee34c…）；GitLab/Gitee/GitHub 三端一致；PyPI 下载产物与本地 sha256 ae889dd2… 逐字节一致
- 批次状态: complete
