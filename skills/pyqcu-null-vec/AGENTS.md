# AGENTS.md — pyqcu-null-vec

Legacy-MG 的 null vector 生成、质量判据与调参技能。

- 规范全文：`SKILL.md`（frontmatter description 为触发依据）
- 硬边界：`nv_tol` **不是**越严越好（1e-2 → 1e-4 会让 `null_ratios`
  从 0.078 恶化到 0.171）；`nv_iters` 2 → 5 构建时间涨 32 倍而质量仅降 7%
- 诊断顺序：先查外层 Krylov（BiCGStab 外层 MG 只有 1.3× 收益），
  再看 `ortho_*`/`galerkin_rel_diff`，最后才考虑增大 `E`
- 已知缺口：QCU↔QUDA 的 null-vector 数值对照**尚未完成**——
  QUDA 无 QMP+QIO，且当前构建未启用 double-precision multigrid
- 维护约定：更新内容时同步 `../AGENTS.md` 技能表（先读后写、最小改动、不代提交）
