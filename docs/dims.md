# PyQCU 张量布局

轴语义固定为：

- `s`：spin；
- `c`：color；
- `d`：gauge direction；
- `p`：parity；
- `x/y/z/t`：时空维，始终是最后四轴。

```text
splited_rank.shape   = [x,y,z,t]
gauge.shape          = [c,c,d,x,y,z,t]
gauge_eo.shape       = [p,c,c,d,x,y,z,t]
fermion.shape        = [s,c,x,y,z,t]
fermion_eo.shape     = [p,s,c,x,y,z,t]
wilson_term.shape    = [s,c,s,c,x,y,z,t]
wilson_term_eo.shape = [p,s,c,s,c,x,y,z,t]
clover_term.shape    = [s,c,s,c,x,y,z,t]
clover_term_eo.shape = [p,s,c,s,c,x,y,z,t]
```

parity 轴只在 EO 布局出现；full 布局不包含 `p`。HDF5 的 `zyxt` 内部顺序必须通过
项目 I/O 转换函数与运行时 `xyzt` 布局互转，不能手工重排后混用。

## 并行分块与数据切片术语

为避免 `slab` / `sub` 词义混用，PyQCU 的代码、文档和报告统一按以下约定使用：

| 术语 | 含义 | 典型位置 / 备注 |
|---|---|---|
| **rank-local block / local lattice** | MPI 进程网格划分后，当前 rank 实际拥有的四维矩形子格；局部尺寸写入 `local_lattice` / `local_shape`，全局起点写入 `starts`；parity 布局下时间维减半为 `T/2` | 首选用词；对应变量 `gauge_local` / `source_local`，不要仅写 `sub` |
| **rank-local slab / QDP slab** | 在 I/O、LIME/HDF5 读取与 native 测试语境中，对上一条 rank-local block 的简称：全局数组/文件上的一个四维 hyperslab，**不是一维时间片**；文件里不一定连续（HDF5 需跨轴选择） | `read_lime_gauge_slab(path, starts, local_shape)` 返回 QDP `[dir, nt, nz, ny, nx, 3, 3]`；`_read_block` 返回 rank block |
| **I/O `slab` 模式** | HDF5 读取方式 `mode="slab"`：每个 rank 独立按 hyperslab 读取自己的 block；与 collective 的 `mode="mpio"` 相对。它只是 I/O 路径名，不是几何对象 | `pyqcu/test/ledger_csv.py`、`pyqcu/test/native.py` |
| **t-slab / t band** | 沿时间轴切出的连续条带（如全格点内存受限残差每次算一段 `t`）；可跨越多个 rank 的全局视角，**不是 MPI 分块** | `pyqcu/test/native.py` 的 `tiled t slab` |
| **face slab / face plane** | 每个坐标轴两端的一层边界面，用于 halo 交换；不是 rank-local block | `pyqcu/torch/tools/_mpi_roll.py`、`pyqcu/test/kupl_qcu.py` |
| **prefix sub-volume（sub-volume）** | 用户显式请求的、从输入 LIME/HDF5 全局格点截取的前缀小块（`--lat` 小于输入格点）；保留原始 links，**seams 非周期**；不是 MPI rank 分块 | `prepare_case.py`、`mpi/solve_case.py --lat`，manifest 字段 `sub_volume` |
| **local subdomain** | 拓扑文档中对 MPI rank 负责区域的称呼，语义等同 rank-local block；数据/布局语境优先写 rank-local block/lattice | `docs/cuda_execution_topology.md` |
| **sublattice** | 偶/奇 checkerboard 子格或粗层 checkerboard/block 子格（相对 parity/coarse grid），与 MPI rank 分块无关 | `pyqcu/torch/dslash/_operator.py` |

写作约定：

- MPI 分块优先写 `rank-local block` 或 `local lattice`，字段沿用
  `local_lattice` / `local_shape` / `starts`；
- `slab` 只在明确上下文中使用：`rank-local slab`、I/O `slab` 模式、`t-slab`、
  `face slab`；首次出现时写全限定词；
- 截断全局输入格点一律写 `prefix sub-volume`（或字段名 `sub_volume`），不要与
  rank-local block 混称；
- 偶/奇或粗块子格只写 `sublattice`。
