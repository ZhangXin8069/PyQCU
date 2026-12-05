# AGENTS.md — pyqcu-multigrid

MultiGrid setup 与 cache 的硬性要求技能。

- 规范全文：`SKILL.md`（frontmatter description 为触发依据）
- **硬边界 1**：同端 solve 必须用同端 cache 生成器。CUDA/KUPL 必须走各自的
  `applyMultigridBuildNullVectorsQcu`（C++ 内核），不得用 torch 的
  `build_schur_levels`。唯一豁免是 transition ≥2（C++ 无法表示 33-tensor 父层），
  只能走 `pyqcu.testing.simple.mg_transition`。
- **硬边界 2**：setup 慢是缺陷不是约束。两级 MG 的 setup 应与一次 solve
  同量级；若需几百秒，先查是否误用 Python builder。
- **评估口径**：必须做 fine-only × MG × {bicgstab,fgmres,ca-gcr} 的 2×3 消融，
  单测 MG 一侧无法归因。默认外层 `ca-gcr`；`cg` 已 fail-closed。
- 维护约定：更新内容时同步 `../AGENTS.md` 技能表（先读后写、最小改动、不代提交）
