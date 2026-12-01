# AGENTS.md — pyqcu-env-bscc

BSCC 集群（paraai 节点 / A100-PCIE-40GB / bscc-v20261015）上 PyQCU 与 PyQUDA 的环境复现技能。

- 规范全文：`SKILL.md`
- 按需读取：`references/environment-facts.md`（硬件/模块/分区/路径/指纹）、
  `references/pyquda-install.md`（安装与三类故障模式）、
  `references/job-templates.md`（登录节点纪律 + sbatch 模板 + 5/10 分钟看门狗）
- 可执行模板：`scripts/bscc_job_template.sh`（改 `-J` 与 `run_payload()` 即可用）
- 硬边界：登录节点禁止全量测试与后台常驻；GPU 作业一律 `sbatch`；`gpu_mig` 本账号无权。
- 更新环境后必须同步 `references/environment-facts.md` 的指纹与实测基线，再跑
  `audit-docs-skills.py` 与 `form-audit.sh`。
