# AGENTS.md — pyqcu-env-ac9r

AC9R 集群（`xahdtest` / DCU Z100SM / gfx906 / DTK 25.04.2）上 PyQCU 与 PyQUDA 的环境复现技能。

- 规范全文：`SKILL.md`
- 按需读取：`references/environment-facts.md`（硬件/模块/分区/指纹）、
  `references/quda-build.md`（QUDA 源码构建与十种失败模式）、
  `references/pyquda-install.md`（扩展构建 + torch-HIP 绑定）、
  `references/job-templates.md`（登录节点纪律 + sbatch 模板 + 看门狗）
- 可执行模板：`scripts/ac9r_job_template.sh`
- 硬边界：登录节点无 DCU；每作业 1 卡、`-c` ≤ 8、不写 `--mem`；切 DTK 须先
  `unset LOADEDMODULES _LMFILES_`；更新环境后同步 `environment-facts.md` 指纹。
