#!/usr/bin/env python3
"""Write the real Excel .xlsx workbook with annotation comments.

Called from :mod:`make_measurements_workbook` (historical Kunshan workbook) and
:mod:`make_ac9r_aligned_workbook` (aligned corrected AC9R workbook).  The same
``SHEET_ORDER`` rows that feed the Markdown mirror are written to
``docs/...xlsx``; each workbook has ``00_README`` plus its data tables.  Callers
can pass ``readme_meta``/``sheet_extra_notes`` to override boilerplate without
forking this writer.  Every data sheet has a title row,
a description row, an annotation row, header cell comments for every column,
freeze panes under the header, an auto-filter, status colouring, and targeted
comments on FAIL / best-pair cells.  Requires ``openpyxl``; on Kunshan it is
installed into ``data/tmp/kunshan-bench/pydeps`` with::

    python3 -m pip install --target data/tmp/kunshan-bench/pydeps openpyxl
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

COMMENT_AUTHOR = "PyQCU benchmark"
COMMENT_WIDTH = 460
COMMENT_HEIGHT = 190

# ---------------------------------------------------------------------------
# Column comments.  Every header in the 27 data sheets has a dedicated note;
# unknown future columns fall back to a generic schema note.
# ---------------------------------------------------------------------------
COLUMN_NOTES: dict[str, str] = {
    "acceptance": "PyQCU 报告内部残差接受阈值 residual_acceptance（dtype-floor，如 c64 2.44140625e-4）；仅作记录，不是本工作簿严格门",
    "alloc_cpus": "sacct 分配 CPU 核数（AllocCPUS）",
    "area": "工程问题领域/模块",
    "args": "该候选配置传给官方求解入口的额外命令行参数",
    "artifact": "预 smearing / 源验证产物名称",
    "aux": "tune key 辅助信息（mass/csw/stout/phase/levels/dof/mg_grid 等）",
    "backend": "backend 标识（cuda-qcu-cxx / torch-cpu / cpu-kupl 等）",
    "best_label": "tune 搜索选中的候选 label",
    "best_seconds": "tune 搜索选中候选的耗时（秒）",
    "block_ortho_seconds": "setup 子阶段：block 正交化耗时（秒）",
    "bytes": "输入文件字节数",
    "case": "验证/最佳对照案例标签",
    "category": "源文件类别",
    "cell": "6 格矩阵单元名（如 raw_point / stout_wall）",
    "check_metric": "验证检查指标名（如 unitarity）",
    "check_value": "验证检查指标数值",
    "clover_patch_seconds": "setup 子阶段：Clover patch 构建耗时（秒）",
    "clover_seconds": "setup 子阶段：Clover 组装耗时（秒）",
    "coarse_reported": "报告中的 coarse 几何（patch 重叠几何；见 00_README 说明）",
    "config": "候选配置名（refer/huzc/bench_pyqcu_pyquda.py 定义）",
    "converged": "求解器报告是否收敛",
    "cosine": "PyQCU 与 QUDA 解的余弦相似度",
    "csw": "Clover Wilson 的 csw 参数",
    "dataset": "ABBA 数据集标签",
    "description": "配置/工作表描述",
    "dtype": "求解精度：c64 = complex64 / c128 = complex128",
    "elapsed": "sacct Elapsed 时间字符串（时:分:秒）",
    "elapsed_s": "sacct Elapsed 换算秒数",
    "end_to_end_s": "编排器端到端墙钟（秒，含读场/setup；resume 复用行可能为空）",
    "entry": "调用的官方生产入口/操作",
    "env": "附加环境变量",
    "evidence": "问题证据路径/作业号/日志",
    "experiment": "实验分组标签",
    "extra": "额外验证信息",
    "fastest_strict_pass_arm": "该格点最快严格门通过档（side:config）",
    "fastest_strict_pass_s": "该格点最快严格门通过档 solve median（秒）",
    "fine_full_reported": "报告中的 fine full 几何（重叠 patch 几何）",
    "fine_odd_reported": "报告中的 fine odd 几何（重叠 patch 几何，不一定等于 rank 本地格点）",
    "fix": "修复/规避措施",
    "format": "输入格式标识",
    "forward": "预 smearing 参数 JSON 字符串",
    "galerkin_relative_error": "Galerkin 校验相对误差",
    "galerkin_validated": "Galerkin 校验是否执行/通过",
    "galerkin_validation_seconds": "setup 子阶段：Galerkin 校验耗时（秒）",
    "gate_pass": "严格门判定：run 表要求 report status==PASS 且 converged 且 independent true_residual<=1.05*tol；解向量表要求 relative_l2<=solution_tolerance",
    "gauge_patch_seconds": "setup 子阶段：gauge patch 读取/构建耗时（秒）",
    "generator": "输入文件生成器/来源",
    "geometry": "tune key 几何字符串",
    "gram_max_abs_error": "null vector 正交化 Gram 误差",
    "grid": "MPI 进程网格（x y z t）",
    "host_transfer_seconds": "setup 子阶段：host transfer 耗时（秒）",
    "id": "事故/条目编号",
    "input_lime": "输入 LIME 路径",
    "input_sha256": "输入 LIME SHA256",
    "is_best_pair": "是否为主验收配对（该验证批各侧最快严格门通过配置）",
    "item": "环境/指纹项名称",
    "iterations": "每解外层迭代数中位（与 iterations_source 配合）",
    "iterations_per_solve": "每次 solve 的迭代数列表（warmup+repeat）",
    "iterations_source": "迭代数解析来源（报告字段/原生日志正则）",
    "iterations_total": "全部 solve 累计迭代数",
    "job_id": "Slurm 作业号",
    "job_ids": "相关 Slurm 作业号列表",
    "job_name": "Slurm 作业名",
    "kind": "输入类型（raw LIME / stout LIME / source 等）",
    "label": "tune 候选标签",
    "lattice": "格点维度 Lx×Ly×Lz×Lt",
    "local_stencil_batch_size": "stencil 构建 batch size 参数",
    "local_stencil_window": "stencil 构建窗口参数",
    "lonv_exchange_seconds": "setup 子阶段：LONV 交换耗时（秒）",
    "mad_seconds": "tune 候选样本 MAD（秒）",
    "mass": "Wilson 夸克质量参数 mass=-0.277",
    "median_seconds": "tune 候选 timed solve 中位（秒）",
    "method": "setup 构建方法",
    "mu_post": "MG 外层后平滑/mu 参数 mu_post",
    "mu_pre": "MG 外层前平滑/mu 参数 mu_pre",
    "n_samples": "tune 候选测量样本数",
    "nnodes": "sacct 分配节点数",
    "norm_ratio_qcu_over_quda": "解范数比 ||x_qcu|| / ||x_quda||",
    "note": "备注/口径警告/证据说明",
    "null_basis": "null vector 基约定",
    "null_vector_seconds": "setup 子阶段：null vector 构建耗时（秒）",
    "null_vector_total_seconds": "setup 子阶段：null vector 总耗时（秒）",
    "outcome": "人工核对后的作业结果/结论",
    "outer": "MG 外层求解器类型（fgmres / bicgstab / mr 等）",
    "output_bytes": "输出 LIME 文件字节数",
    "output_lime": "输出 LIME 路径",
    "output_sha256": "输出 LIME SHA256",
    "partition": "Slurm 分区",
    "path": "文件路径（相对仓库或绝对）",
    "purpose": "人工整理的作业目的",
    "qcu_best_arm": "PyQCU 该格点最佳臂（严格门通过）",
    "qcu_best_over_quda_best": "PyQCU 最佳耗时 / QUDA 最佳耗时；>1 表示 PyQCU 慢于 QUDA",
    "qcu_best_s": "PyQCU 该格点最佳 solve median（秒）",
    "qcu_bicg_config": "PyQCU BiCGStab 配置名",
    "qcu_bicg_gate": "PyQCU BiCGStab 严格门 PASS/FAIL",
    "qcu_bicg_it": "PyQCU BiCGStab 每解迭代数",
    "qcu_bicg_res": "PyQCU BiCGStab 独立真残差",
    "qcu_bicg_s": "PyQCU BiCGStab solve median（秒）",
    "qcu_config": "PyQCU 配置名",
    "qcu_iter": "PyQCU 每解迭代数",
    "qcu_iterations": "PyQCU 每解迭代数（解向量表）",
    "qcu_median_s": "PyQCU solve median（秒）",
    "qcu_mg_config": "PyQCU MG 配置名",
    "qcu_mg_gate": "PyQCU MG 严格门 PASS/FAIL",
    "qcu_mg_it": "PyQCU MG 每解迭代数",
    "qcu_mg_res": "PyQCU MG 独立真残差",
    "qcu_mg_s": "PyQCU MG solve median（秒）",
    "qcu_mg_tune": "PyQCU MG 调优选中的 outer",
    "qcu_over_quda": "qcu time / quda time；>1 表示 PyQCU 慢于 QUDA",
    "qcu_pooled_max_s": "ABBA pooled steady 样本最大 solve 时间（秒）",
    "qcu_pooled_median_s": "ABBA pooled steady 样本中位（秒）",
    "qcu_pooled_min_s": "ABBA pooled steady 样本最小（秒）",
    "qcu_run_max_s": "ABBA run-median 最大值（秒）",
    "qcu_run_median_med_s": "ABBA run-median 的中位数（秒）",
    "qcu_run_min_s": "ABBA run-median 最小值（秒）",
    "qcu_runs": "ABBA PyQCU run 数",
    "qcu_samples": "ABBA PyQCU pooled steady 样本数",
    "qcu_solution_sha256": "PyQCU canonical 解文件 SHA256（比较后文件可能已删除）",
    "qcu_true_res": "PyQCU 独立真残差",
    "qcu_true_residual": "PyQCU 独立真残差（解向量表）",
    "quda_best_arm": "QUDA 该格点最佳臂（严格门通过）",
    "quda_best_s": "QUDA 该格点最佳 solve median（秒）",
    "quda_bicg_config": "QUDA BiCGStab 配置名",
    "quda_bicg_gate": "QUDA BiCGStab 严格门 PASS/FAIL",
    "quda_bicg_it": "QUDA BiCGStab 每解迭代数（rank 最大值）",
    "quda_bicg_res": "QUDA BiCGStab 独立真残差",
    "quda_bicg_s": "QUDA BiCGStab solve median（秒）",
    "quda_config": "QUDA 配置名",
    "quda_iter": "QUDA 每解迭代数",
    "quda_iterations": "QUDA 每解迭代数（解向量表）",
    "quda_median_s": "QUDA solve median（秒）",
    "quda_mg_config": "QUDA MG 配置名",
    "quda_mg_gate": "QUDA MG 严格门 PASS/FAIL",
    "quda_mg_it": "QUDA MG 每解迭代数",
    "quda_mg_res": "QUDA MG 独立真残差",
    "quda_mg_s": "QUDA MG solve median（秒）",
    "quda_pooled_max_s": "ABBA QUDA pooled steady 样本最大 solve 时间（秒）",
    "quda_pooled_median_s": "ABBA QUDA pooled steady 样本中位（秒）",
    "quda_pooled_min_s": "ABBA QUDA pooled steady 样本最小（秒）",
    "quda_run_max_s": "ABBA QUDA run-median 最大值（秒）",
    "quda_run_median_med_s": "ABBA QUDA run-median 的中位数（秒）",
    "quda_run_min_s": "ABBA QUDA run-median 最小值（秒）",
    "quda_runs": "ABBA QUDA run 数",
    "quda_samples": "ABBA QUDA pooled steady 样本数",
    "quda_solution_sha256": "QUDA canonical 解文件 SHA256（比较后文件可能已删除）",
    "quda_true_res": "QUDA 独立真残差",
    "quda_true_residual": "QUDA 独立真残差（解向量表）",
    "rank0_local_fine_odd": "rank0 本地 fine odd 几何 [x,y,z,t]",
    "rank0_local_lattice": "rank0 本地格点 [x,y,z,t]",
    "ranks": "MPI rank 数 / 设备数",
    "relative_l2": "||x_qcu - x_quda||_2 / ||x_qcu||_2",
    "relative_max_abs": "max|x_qcu - x_quda| / max|x_qcu|",
    "report_file": "对应比较/报告 JSON 路径",
    "resumed": "是否 --resume 复用已有 PASS report",
    "root_cause": "问题根因",
    "rows": "该源文件对应工作表行数",
    "sacct_state": "sacct 调度器状态（COMPLETED / CANCELLED by ... / FAILED 等）",
    "samples_s": "tune 候选各样本耗时列表（秒，分号分隔）",
    "seconds": "setup 总秒数（旧字段；总耗时可用 total_seconds）",
    "selected": "是否为 tune 胜者",
    "setup_s": "setup 墙钟（秒）；PyQCU 取 in_run_setup.total_seconds，QUDA 取 gauge_load_setup.median_seconds",
    "sha256": "文件 SHA256",
    "sheet": "源文件对应的 worksheet",
    "side": "PyQCU / QUDA",
    "smearing": "规范场 smearing 档：raw 或 stout (1×0.125)",
    "solution_tolerance": "解向量相对 L2 容差：c64 1e-4 / c128 1e-6",
    "solve_max_s": "solve 样本最大（秒）",
    "solve_median_s": "solve 样本中位墙钟（秒；不含 setup）",
    "solve_min_s": "solve 样本最小（秒）",
    "solve_samples_s": "solve 样本墙钟列表（秒）",
    "solve_seconds": "tune 候选 solve 耗时（秒）",
    "source": "本行数据来源/脚本",
    "source_experiment": "tune 候选所属实验",
    "source_file": "原始 report/summary JSON 路径",
    "source_kind": "源类型：point / wall / laplace-eigen",
    "stencil_seconds": "setup 子阶段：stencil 构建耗时（秒）",
    "supplied_null_vectors": "是否复用外部提供的 null vector（True/False）",
    "stencil_total_seconds": "setup 子阶段：stencil 总耗时（秒）",
    "status": "报告状态 PASS/FAIL/MISSING/stub",
    "symptom": "问题现象",
    "t_boundary": "时间方向边界相位（-1 表示 t 反周期）",
    "tol": "求解器容差：c64 1e-6 / c128 1e-8",
    "total_seconds": "PyQCU in-run setup 总墙钟（秒，权威值）",
    "transform_applied": "诊断中施加的自旋基变换（None=无；V=历史变换）",
    "true_residual": "独立真残差（相对范数）",
    "two_stage_s": "two-stage 总耗时（秒，若配置启用）",
    "value": "指纹值",
    "variant": "诊断变体（raw / raw+V / V 等）",
    "warmup_s": "warmup solve 墙钟（秒；不计入 median）",
    "instance": "混合精度 BiCGStab 实测实例标签（格点/rank/入口/源类型；28 表为派生对照视图，不新增实测）",
    "qcu_mixed_kind": "真正的 QCU 混合精度 Clover BiCGStab 路径类型（standalone applyCloverBistabCgQcu G40：c64 Krylov + c128 reliable updates；AC9R 2026-12-16 起多 rank G40 已实测并填充 28 表 5 个多 rank 行）",
    "qcu_mixed_config": "QCU 混合精度 BiCGStab 配置名",
    "qcu_mixed_median_s": "QCU 混合精度档 solve median（秒）",
    "qcu_mixed_iterations": "QCU 混合精度档每解迭代数（fine it 或报告迭代数）",
    "qcu_mixed_iterations_source": "QCU 混合精度档迭代数来源（原生日志/报告字段）",
    "qcu_mixed_true_residual": "QCU 混合精度档独立真残差",
    "qcu_mixed_setup_s": "QCU 混合精度档 in-run setup 总耗时（秒；无则空）",
    "qcu_mixed_status": "真正 QCU 混合精度 Clover BiCGStab 状态；PASS 或 实测缺口,待补齐（未测/不重测，不填估计值）",
    "qcu_mixed_gate_pass": "QCU 混合精度档严格门判定（PASS/FAIL）",
    "qcu_mixed_job_id": "QCU 混合精度档测试/补测 Slurm 作业号",
    "qcu_mixed_source_sheet": "该 QCU 混合精度原始行所在工作表（派生视图值来源）",
    "same_instance_baseline_source": "同实例对照基线的来源工作表/作业",
    "qcu_full_config": "同实例 QCU 均匀 full c128 BiCGStab 配置名",
    "qcu_full_median_s": "同实例 QCU full c128 solve median（秒）",
    "qcu_full_iterations": "同实例 QCU full c128 每解迭代数",
    "qcu_full_true_residual": "同实例 QCU full c128 独立真残差",
    "qcu_full_status": "同实例 QCU full c128 报告状态",
    "qcu_full_job_id": "同实例 QCU full c128 作业号",
    "quda_mixed_config": "同实例 QUDA 混合精度 c128 BiCGStab 配置名",
    "quda_mixed_median_s": "同实例 QUDA mixed c128 solve median（秒）",
    "quda_mixed_iterations": "同实例 QUDA mixed c128 每解迭代数（rank 最大值）",
    "quda_mixed_true_residual": "同实例 QUDA mixed c128 独立真残差",
    "quda_mixed_status": "同实例 QUDA mixed c128 报告状态",
    "quda_mixed_job_id": "同实例 QUDA mixed c128 作业号",
    "quda_full_config": "同实例 QUDA 均匀 full c128 BiCGStab 配置名（未测为空）",
    "quda_full_median_s": "同实例 QUDA full c128 solve median（秒；未测为空）",
    "quda_full_iterations": "同实例 QUDA full c128 每解迭代数（rank 最大值；未测为空）",
    "quda_full_true_residual": "同实例 QUDA full c128 独立真残差（未测为空）",
    "quda_full_status": "同实例 QUDA full c128 报告状态（未测为空）",
    "quda_full_job_id": "同实例 QUDA full c128 作业号（未测为空）",
    "qcu_mixed_over_qcu_full": "比值 = QCU mixed median / QCU full median；<1 表示混合更快，>1 更慢",
    "qcu_mixed_over_quda_mixed": "比值 = QCU mixed median / QUDA mixed median；>1 表示 QCU 慢于 QUDA",
    "qcu_mixed_over_quda_full": "比值 = QCU mixed median / QUDA uniform full median（无对照则为空）",
    "comparison_note": "同实例对照口径、缺失项与注意事项；无实测值不填估计值",
}

SHEET_EXTRA_NOTES: dict[str, str] = {
    "01_BestSummary": "行口径：raw point 各格点/rank/precision 的双方最佳严格门通过档；ABBA 行为 8 次 run-median 的中位数；严格门=status PASS & converged & true_residual<=1.05*tol。",
    "02_Environment": "环境指纹记录（非性能测量行）；来源为任务书 §2 与实测命令。",
    "03_Inputs": "所有规范场/源文件身份（路径、字节数、SHA256、质量/csw/t 边界/生成器）；两侧读同一输入。",
    "04_ConfigDefinitions": "候选配置定义；args/env 是实际传给官方入口的参数与环境；source 指向编排器/脚本定义。",
    "05_MatrixSummary": "每格点×dtype 汇总四档（qcu BiCG、quda BiCG、qcu best MG、quda MG）；只有严格门 PASS 才可作为候选；FAIL 原样保留。",
    "06_ABBA_Summary": "ABBA = 两周期（qcu-quda-quda-qcu）共 8 run；同时报告 run-median 统计与 pooled steady sample 统计。",
    "07_L24_Sweep_r4": "每行一个实测 run；计时/残差/迭代来自 report.json；空值=原始报告未提供（不是 0）；FAIL/stub 保留。",
    "08_L32_Sweep_r4": "每行一个实测 run；[007] srun timeout stub 标为 FAIL，保留作为证据。",
    "09_L32_c128_rerun": "L32 r4 c128 BiCGStab 重跑；每行一个实测 run。",
    "10_L24_r1_mixed_bicg": "L24 r1 solve_case MG 入口 full/mixed 4 行原始 run（applyCloverMultigridQcu，非 standalone Clover BiCGStab；QCU mixed env no-op 已记录）。真正 G40 Clover BiCGStab 混合精度同实例对照见 28_QCU_MixedPrecision_BiCGStab。",
    "11_Extras_NonSummary": "不在原始 summary 中的实测报告（standalone G40 full/mixed、two-stage、同质 c128 MG、L32 独立 best-MG tune c128），以及 MG 混合层级 run_mixed() 补测原始行（L24 r2、L32 r2；c128 fine + c64 coarse/fine64，固定 outer=bicgstab；L24 r4 补测暂时放弃未执行）。注意 run_mixed()/mg_best 是 Legacy-MG 求解器，不是 Clover BiCGStab；真正 G40 BiCGStab 对照见 28_QCU_MixedPrecision_BiCGStab。",
    "12_ABBA_L24_r4": "L24 4-rank ABBA 8 run × 2 precision；每行一个 run。",
    "13_ABBA_L32_r4": "L32 4-rank ABBA 8 run × 2 precision；每行一个 run。",
    "14_2rank_Best": "2-rank 最佳配置 L24/L32；每行一个 run；srun 逐 task 绑定。",
    "15_Matrix_L24_r4": "L24 6 格矩阵（raw/stout × point/wall/laplace-eigen）× 8 档 = 48 行；stout 1×0.125 近奇异，FAIL 原样保留。",
    "16_Matrix_L32_r4": "L32 6 格矩阵 × 8 档 = 48 行；stout 1×0.125 近奇异，FAIL 原样保留。",
    "17_L48_grid1118": "L48 grid [1,1,1,8] 首轮：2 PASS + 7 失败记录（无报告）；不可与 grid214 直接混比。",
    "18_L48_grid214": "L48 grid [2,1,1,4] 最终 9 档；c128 MG 为 coarse-c64 only（无 fine64）；解向量验证脚本使用同口径。",
    "19_TuneCandidates": "pyqcu.tools.tune 全部候选样本（11 候选 × 30 报告 = 330 行；每候选 1 次 timed solve）；selected=True 标胜者。",
    "20_SetupBreakdown": "PyQCU in-run MG setup 分项；fine_odd_reported/fine_full_reported/coarse_reported 是 build_coarse_assets 重叠 patch 几何，不是 rank 本地格点；rank0_local_lattice/rank0_local_fine_odd 为实际本地几何；总耗时看 total_seconds。",
    "21_Smoke_QUDA_Binding": "冒烟、tune 冒烟、QUDA 冒烟与 srun 绑定探针；每行一个实测 run。",
    "22_Prestout_SourceValidation": "stout 预 smearing 与 laplace-eigen 源验证记录（非性能测量行）；含输入/输出 SHA256 与检查指标。",
    "23_JobLedger": "全部 sacct 作业台账 + 人工目的/结果说明；sacct_state 是调度器状态，实际结果以 outcome 为准。",
    "24_IncidentsAndFixes": "工程缺陷、失败证据与修复记录；详细历史见任务书与工作簿 23/25 表。",
    "25_SourceFiles": "数据源文件索引（排除 dryrun 与 L48 重复副本）；部分大解文件已迁移至 ~/tmp 或比较后删除，哈希/JSON 路径保留。",
    "26_SolutionComparison": "PyQCU vs QUDA canonical [spin,color,x,y,z,t] 直接解向量比对（103 个候选对）；主验收 best 对=各验证组各侧最快严格门通过配置（36/36 PASS）；4 个非 best 诊断 FAIL 保留；容差 c64 1e-4、c128 1e-6。",
    "27_SpinBasisDiagnostic": "L24 r1 自旋基诊断：当前入口 raw 直接比对通过；历史 V 变换反而失配（仅诊断，不可用于生产）。",
    "28_QCU_MixedPrecision_BiCGStab": "仅真正 QCU 混合精度 Clover BiCGStab（standalone applyCloverBistabCgQcu G40：c64 Krylov + c128 reliable updates/polish）同实例对照：Kunshan 实测 L24 r1；多 rank 5 行（L24 r2/r4、L32 r2/r4、L48 r8 raw point）原为 **实测缺口,待补齐**，已于 2026-12-16 用 AC9R full-build QUDA 同实例实测填充（cuda-qcu 最终库 sha256 5e13ac8e…（含 halo staging copy-stream 重叠），QUDA full-build 库 sha256 0ef07a60…，同 raw LIME/point 源，warmup 1/repeat 3；该批 QUDA 为 QUDA_ENABLE_TUNING=0 历史 tune-off，cuda-qcu c128 full、G40 mixed、c64 当时快于 tune-off QUDA；满血 tuned QUDA 对齐重测见 docs/ac9r_aligned_best_config_full_tuned_quda_measurements.xlsx 与 logs/v202612170615.txt、benchmark §6.10.1，比率见各行 comparison_note、§6.9 与 logs/v202612161952.txt）。**严重测试bug I31**：旧版误把 Legacy-MG 混合层级 run_mixed()/mg_best_c128/bicg_c128_mixed_mg 当作 QCU 混合精度 BiCGStab 并做成与 bicg_c128 的对照；MG 与 Clover BiCGStab 不是同一求解器，相关行已移出本表并保留在 11/15/16/18 表并标注 Legacy-MG（非 BiCGStab）。AC9R 上 cuda-qcu multi-rank G40 mixed 已补齐（最终库 5e13ac8e…）；早期 KUPL 2-rank smoke 见 logs/v202612090617.txt（非 CUDA 数据）。",
}


def column_note(header: str) -> str:
    return COLUMN_NOTES.get(
        header,
        f"字段 {header}：原始报告/编排器 schema 字段；详见 00_README 与对应源 JSON。",
    )


def _xlsx_text(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    text = ILLEGAL_CHARACTERS_RE.sub("", text)
    return text[:32767]


def _xlsx_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        return value
    if isinstance(value, (list, tuple)):
        return ";".join(_xlsx_text(_xlsx_value(item)) for item in value)
    if isinstance(value, dict):
        return _xlsx_text(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return _xlsx_text(value)


def _md_plain(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    return text.replace("`", "").strip()


def _readme_rows(sheet_order: Sequence[tuple[str, str, Sequence[str], Sequence[dict[str, Any]]]],
                 readme_text: str,
                 meta: Mapping[str, str] | None = None,
                 sheet_extra_notes: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    meta = dict(meta or {})
    notes = dict(SHEET_EXTRA_NOTES)
    if sheet_extra_notes:
        notes.update(sheet_extra_notes)
    rows: list[tuple[str, str]] = [
        ("工作簿", "昆山超算 PyQCU vs PyQUDA/QUDA 实测数据工作簿（真实 Excel .xlsx，含列批注与读数说明）"),
        ("生成脚本", "refer/huzc/make_measurements_workbook.py + workbook_xlsx.py（从 data/tmp/kunshan-bench JSON/TSV 自动生成，无手填耗时/残差）"),
        ("生成时间", time.strftime("%Y-%m-%d %H:%M:%S %Z")),
        ("数据源", "data/tmp/kunshan-bench/**/*.json 与 data/tmp/kunshan-bench/sacct_20261214_20261215.tsv"),
        ("任务书/结论", "docs/kunshan_pyquda_pyqucu_benchmark.md（完整任务书、结论、限制与复现）"),
        ("Markdown 镜像", "docs/kunshan_pyquda_pyqucu_measurements-xlsx.md（同一份 29 表 Markdown 版本）"),
        ("生成依赖", "openpyxl（本机安装在 data/tmp/kunshan-bench/pydeps；复现命令：python3 -m pip install --target data/tmp/kunshan-bench/pydeps openpyxl）"),
        ("工作表数量", f"{len(sheet_order) + 1} 个工作表：00_README + {len(sheet_order)} 个数据表"),
    ]
    sol = next((rows_ for title, _, _, rows_ in sheet_order
                if title == "26_SolutionComparison"), [])
    if sol:
        npass = sum(1 for r in sol if r.get("gate_pass") == "PASS")
        nfail = sum(1 for r in sol if r.get("gate_pass") == "FAIL")
        nbest = sum(1 for r in sol if r.get("is_best_pair"))
        nbest_pass = sum(1 for r in sol if r.get("is_best_pair") and r.get("gate_pass") == "PASS")
        rows.append(("解向量验收", f"{len(sol)} 个候选配置对，PASS {npass} / FAIL {nfail}；主验收 best 对 {nbest_pass}/{nbest} PASS"))
    rows += [
        ("使用提示", "每个数据表第 1 行是表名，第 2/3 行是说明与注释，第 4 行是表头（含列批注）；冻结窗格在第 4 行下，筛选在表头行；点击表头或带批注的单元格查看说明。"),
        ("颜色图例", "绿色 = PASS / True；红色 = FAIL / False / CANCELLED / MISSING；蓝色 = is_best_pair=True（主验收配对）或 selected=True（tune 胜者）。颜色仅为阅读辅助，原始布尔/字符串值仍在单元格中。"),
        ("空值语义", "空单元格 = 原始报告/编排器未提供或不适用（如 BiCG 无 setup 分项、resume 复用行无 end_to_end），不是 0。"),
        ("数值精度", "原始 JSON 浮点以 Excel double 数值写入（未人工四舍五入）；openpyxl 序列化约为 16 位有效数字（1 ULP 级舍入，Excel 本身显示约 15 位）；需要完整 17 位 repr 请对照 Markdown 镜像或源 JSON。Excel 显示宽度/常规格式可能截断显示，可查看编辑栏或增大列宽/设置科学计数格式。"),
        ("列表/字典编码", "列表用分号 `;` 连接；字典用紧凑 JSON 字符串；与 Markdown 镜像编码一致（见列批注）。"),
        ("缺失/失败保留", "FAIL、stub、CANCELLED、MISSING 原始记录均保留；严格门未通过/缺失臂按硬门不进入最佳或主验收，具体见 24_IncidentsAndFixes、23_JobLedger 与 26_SolutionComparison。"),
    ]
    rows = [(key, meta.get(key, value)) for key, value in rows]
    if meta.get("历史口径警示"):
        rows.insert(0, ("历史口径警示", meta["历史口径警示"]))
    for line in readme_text.splitlines():
        match = re.match(r"^- \*\*(.+?)\*\*：?(.*)$", line)
        if match:
            rows.append((_md_plain(match.group(1)), _md_plain(match.group(2))))
    for title, desc, headers, data in sheet_order:
        extra = notes.get(title, "")
        tail = f"：{extra}" if extra else ""
        rows.append((f"Sheet {title}", f"{desc}（{len(data)} 行 × {len(headers)} 列）{tail}"))
    return rows

def _apply_status_style(cell, header: str, value: Any, styles: dict[str, Any]) -> None:
    if header in ("gate_pass", "status", "sacct_state", "qcu_mixed_status",
                  "qcu_mixed_gate_pass", "qcu_full_status",
                  "quda_mixed_status", "quda_full_status") and isinstance(value, str):
        upper = value.upper()
        if upper in ("PASS", "TRUE", "COMPLETED"):
            cell.fill = styles["pass_fill"]
            cell.font = styles["pass_font"]
        elif upper in ("FAIL", "FALSE", "MISSING", "STUB") or "CANCEL" in upper or "FAIL" in upper:
            cell.fill = styles["fail_fill"]
            cell.font = styles["fail_font"]
    elif header in ("converged", "galerkin_validated") and isinstance(value, bool):
        cell.fill = styles["pass_fill"] if value else styles["fail_fill"]
        cell.font = styles["pass_font"] if value else styles["fail_font"]
    elif header in ("is_best_pair", "selected") and isinstance(value, bool) and value:
        cell.fill = styles["best_fill"]
        cell.font = styles["best_font"]


def _cell_comment(header: str, title: str, value: Any) -> Comment | None:
    if header == "gate_pass" and value == "FAIL":
        return Comment("严格门 FAIL：保留原始记录，不进入最佳/主验收（原因见 note、对应 summary.json 与任务书 §4.4/§6.7）。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    if header == "status" and isinstance(value, str) and value.upper() == "FAIL":
        return Comment("报告状态 FAIL（或 stub/timeout）；原始记录保留，不当作 PASS。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    if header == "qcu_mixed_status" and value == "暂时放弃":
        return Comment("补测作业排队超时取消，未执行；不得当作测量值或以估计值替代，同实例对照仅供后续补测参考。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    if header == "sacct_state" and isinstance(value, str) and any(k in value.upper() for k in ("FAIL", "CANCEL")):
        return Comment("作业未正常完成；具体阶段结果看 outcome 与对应日志/报告。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    if header == "is_best_pair" and value is True:
        return Comment("主验收配对：该验证组各侧最快严格门通过配置；阈值 c64 relative_l2<=1e-4、c128<=1e-6。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    if header == "selected" and value is True:
        return Comment("tune 搜索选中的胜者候选。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    return None


def write_xlsx(
    path: Path,
    sheet_order: Sequence[tuple[str, str, Sequence[str], Sequence[dict[str, Any]]]],
    readme_text: str,
    *,
    title: str = "昆山超算 PyQCU vs PyQUDA/QUDA 实测数据工作簿",
    subject: str = "Kunshan PyQCU vs PyQUDA/QUDA benchmark measurements and solution verification",
    creator: str = "PyQCU refer/huzc/make_measurements_workbook.py",
    description: str = "All measured runs, tuner candidates, setup breakdowns, job ledger, incidents, solution comparisons and spin-basis diagnostics with cell comments.",
    keywords: str = "PyQCU;PyQUDA;QUDA;Kunshan;benchmark;solution verification",
    readme_meta: Mapping[str, str] | None = None,
    sheet_extra_notes: Mapping[str, str] | None = None,
) -> dict[str, int]:
    """Write the real .xlsx workbook and return sheet/comment/row counts."""
    wb = Workbook()
    wb.remove(wb.active)
    wb.properties.title = title
    wb.properties.subject = subject
    wb.properties.creator = creator
    wb.properties.description = description
    wb.properties.keywords = keywords
    meta = dict(readme_meta or {})
    notes = dict(SHEET_EXTRA_NOTES)
    if sheet_extra_notes:
        notes.update(sheet_extra_notes)

    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    title_fill = PatternFill("solid", fgColor="1F4E78")
    title_font = Font(color="FFFFFF", bold=True, size=13)
    desc_fill = PatternFill("solid", fgColor="D9E2F3")
    desc_font = Font(color="1F1F1F", size=10)
    note_fill = PatternFill("solid", fgColor="FFF2CC")
    note_font = Font(color="7F6000", size=9)
    header_fill = PatternFill("solid", fgColor="2F5597")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    styles = {
        "pass_fill": PatternFill("solid", fgColor="C6EFCE"),
        "pass_font": Font(color="006100", bold=True),
        "fail_fill": PatternFill("solid", fgColor="FFC7CE"),
        "fail_font": Font(color="9C0006", bold=True),
        "best_fill": PatternFill("solid", fgColor="DDEBF7"),
        "best_font": Font(color="1F4E78", bold=True),
    }
    wrap_top = Alignment(wrap_text=True, vertical="top")
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    notes_count = 0
    cell_comments = 0

    # --- 00_README sheet ---------------------------------------------------
    ws = wb.create_sheet("00_README")
    ws.sheet_properties.tabColor = "7F6000"
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 95
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 165
    ws.merge_cells("A1:B1")
    c = ws["A1"]
    c.value = meta.get("页面标题", f"{title} — 00_README / 读数口径")
    c.fill = title_fill
    c.font = title_font
    c.alignment = Alignment(horizontal="left", vertical="center")
    c.comment = Comment(
        "本工作表是整份工作簿的总说明：行数、验收口径、硬门、迭代/计时/setup 定义、ABBA/矩阵/缺失项口径、颜色与批注图例、工作表目录。每个数据表第 1–3 行也有表名/说明/注释，第 4 行表头有逐列批注。",
        COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
    cell_comments += 1
    ws.row_dimensions[1].height = 28
    ws.merge_cells("A2:B2")
    c = ws["A2"]
    script_name = creator[len("PyQCU "):] if creator.startswith("PyQCU ") else creator
    c.value = meta.get("生成说明", (
        f"由 {script_name} + workbook_xlsx.py 从 data/tmp/kunshan-bench JSON/TSV "
        "自动生成；所有实测数值保留原始精度；颜色与批注仅辅助阅读。"))
    c.fill = desc_fill
    c.font = desc_font
    c.alignment = wrap_top
    ws.row_dimensions[2].height = 24
    ws["A3"].value = "项目"
    ws["B3"].value = "内容 / 注释"
    for cell in (ws["A3"], ws["B3"]):
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center
        cell.border = border
        cell.comment = Comment("字段说明：项目=说明主题/工作表名；内容=详细读数口径、图例、数据来源或表描述。", COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
        cell_comments += 1
    ws.row_dimensions[3].height = 24
    readme_rows = _readme_rows(sheet_order, readme_text, meta, sheet_extra_notes)
    for ri, (key, val) in enumerate(readme_rows, start=4):
        ws.cell(row=ri, column=1, value=_xlsx_text(key)).font = Font(bold=True)
        ws.cell(row=ri, column=1).alignment = wrap_top
        ws.cell(row=ri, column=1).border = border
        vc = ws.cell(row=ri, column=2, value=_xlsx_text(val))
        vc.alignment = wrap_top
        vc.border = border
        if key.startswith("Sheet "):
            ws.cell(row=ri, column=1).fill = PatternFill("solid", fgColor="E2EFDA")
        # approximate row height for wrapped long text
        approx = max(len(_xlsx_text(val)) // 95 + 1, len(_xlsx_text(key)) // 25 + 1)
        ws.row_dimensions[ri].height = min(max(approx * 15, 15), 150)
    ws.freeze_panes = "A4"
    ws.auto_filter.ref = f"A3:B{max(3, len(readme_rows) + 3)}"

    # --- data sheets -------------------------------------------------------
    for title, desc, headers, rows in sheet_order:
        ws = wb.create_sheet(title)
        ws.sheet_view.showGridLines = False
        ws.sheet_view.zoomScale = 90
        ncols = len(headers)
        last_col = get_column_letter(ncols)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncols)
        c = ws.cell(row=1, column=1, value=f"{title} — {desc}")
        c.fill = title_fill
        c.font = title_font
        c.alignment = Alignment(horizontal="left", vertical="center")
        c.comment = Comment(
            f"表名: {title}\n说明: {desc}\n{len(rows)} 行 × {len(headers)} 列\n{notes.get(title, '')}",
            COMMENT_AUTHOR, width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
        cell_comments += 1
        ws.row_dimensions[1].height = 28
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncols)
        c = ws.cell(row=2, column=1, value=f"说明：{desc}")
        c.fill = desc_fill
        c.font = desc_font
        c.alignment = wrap_top
        ws.row_dimensions[2].height = 28
        ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=ncols)
        extra = notes.get(title, meta.get("默认表注释", "数据由 JSON/TSV 自动生成；点击表头查看列注释。"))
        source_line = meta.get("数据来源行", "数据来源：data/tmp/kunshan-bench/ 与任务书 §4/§6；列口径见 00_README。")
        c = ws.cell(row=3, column=1,
                    value=f"注释（{len(rows)} 行 × {len(headers)} 列）：{extra} {source_line}")
        c.fill = note_fill
        c.font = note_font
        c.alignment = wrap_top
        ws.row_dimensions[3].height = 42
        # header row 4
        for ci, header in enumerate(headers, start=1):
            hc = ws.cell(row=4, column=ci, value=str(header))
            hc.fill = header_fill
            hc.font = header_font
            hc.alignment = center
            hc.border = border
            hc.comment = Comment(f"{header}：{column_note(header)}", COMMENT_AUTHOR,
                                 width=COMMENT_WIDTH, height=COMMENT_HEIGHT)
            notes_count += 1
            cell_comments += 1
        ws.row_dimensions[4].height = 36
        # data rows 5+
        for ri, row in enumerate(rows, start=5):
            for ci, header in enumerate(headers, start=1):
                val = _xlsx_value(row.get(header))
                cell = ws.cell(row=ri, column=ci, value=val)
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=False)
                _apply_status_style(cell, header, val, styles)
                note = _cell_comment(header, title, val)
                if note is not None:
                    cell.comment = note
                    cell_comments += 1
        last_row = max(4, len(rows) + 4)
        ws.freeze_panes = "A5"
        ws.auto_filter.ref = f"A4:{last_col}{last_row}"
        # widths from sampled values
        for ci, header in enumerate(headers, start=1):
            samples = [str(header)]
            for row in rows[:80]:
                raw = row.get(header)
                if raw is not None:
                    samples.append(_xlsx_text(_xlsx_value(raw)))
            width = max(len(s) for s in samples) + 2
            width = min(max(width, 10), 58)
            if header in ("note", "description", "args", "source_file", "report_file", "path",
                          "evidence", "symptom", "root_cause", "fix", "purpose", "outcome",
                          "input_lime", "output_lime", "forward", "aux"):
                width = max(width, 38)
            ws.column_dimensions[get_column_letter(ci)].width = width
        # tab colours by category
        if title.startswith(("26_", "27_", "28_")):
            ws.sheet_properties.tabColor = "5B9BD5"
        elif title in ("15_Matrix_L24_r4", "16_Matrix_L32_r4", "05_MatrixSummary"):
            ws.sheet_properties.tabColor = "ED7D31"
        elif title.startswith(("07_", "08_", "09_", "10_", "11_", "12_", "13_", "14_", "17_", "18_", "21_")):
            ws.sheet_properties.tabColor = "70AD47"
        elif title.startswith(("01_", "06_")):
            ws.sheet_properties.tabColor = "FFC000"
        elif title.startswith(("23_", "24_")):
            ws.sheet_properties.tabColor = "C00000"
        else:
            ws.sheet_properties.tabColor = "A5A5A5"

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".tmp.", dir=str(path.parent))
    os.close(fd)
    try:
        wb.save(temp_name)
        os.replace(temp_name, path)
        os.chmod(path, 0o644)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return {"sheets": len(sheet_order) + 1, "header_comments": notes_count,
            "all_comments": cell_comments, "readme_rows": len(readme_rows)}
