# AGENTS.md — pyqcu-three-backend-parity

本技能是本库**硬性约定**：三端每阶段进度统一、互相交叉验证、优势共享、
劣势互查；某端环境缺失时仍推进代码，但必须标记“未交叉验证”。

- 正文与四态词表：`SKILL.md`（唯一规范来源）。
- 触发：跨端对齐、移植、阶段验收、单端环境缺失时的推进。
- 关联：`pyqcu-testing`（证据）、`pyqcu-solver`/`pyqcu-multigrid`、各端
  `pyqcu-kupl`/`pyqcu-cuda`/`pyqcu-dslash` 与 `pyqcu-env-*`。
- 硬边界：不得用单端自测宣称三端等价；SKIP 不等于 PASS；未交叉验证不得
  写成“已通过”；墙钟比较必须带硬件身份。
