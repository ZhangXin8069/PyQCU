# AGENTS.md — pyqcu-env-nsls

NSLS 鲲鹏集群（`10.44.9.4` / `q_hpcapp` / Kunpeng-920 aarch64）上 PyQCU 的环境复现技能。

- 规范全文：`SKILL.md`
- 按需读取：`references/environment-facts.md`（登录 vs 计算节点拓扑、HBM、工具链、Python 栈）、
  `references/scheduler.md`（`dsub -s`、`#DSUB`、task model）、
  `references/node-binding.md`（三层绑定与分配公式）、`references/traps.md`（16 个坑）
- 可执行：`scripts/nsls_probe.sh`（计算节点复测全部事实）、`scripts/nsls_job_template.sh`
- 硬边界：绑定只能在计算节点验；必须 source HPCKit `setvars.sh`；必须 `dsub -s`；
  作业脚本放 `/home/share` 不放 `/tmp`；作业脚本不要开 `set -u`。
- 改环境后先跑 `scripts/nsls_probe.sh`，同步 `environment-facts.md`，再跑两个审计。
