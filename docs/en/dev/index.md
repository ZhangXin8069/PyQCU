# Developer guide

This section is for people who modify, build, or benchmark PyQCU. It is not
needed to install the package or run a solve; the user guide starts at
{doc}`../overview`.

## What is here

| Page | Contents |
|---|---|
| {doc}`backends` | Native library discovery, build variables, the flat ABI, lifecycle, and execution topology |
| {doc}`performance` | Measurement protocol, acceptance floors, historical comparisons |
| {doc}`testing` | Formal quick gates, source-checkout suites, production workers, MPI entries |
| `docs/examples.md` (source checkout) | Migration map from the old top-level `examples/` to `pyqcu/testing/` |

## Project material outside the site

* `skills/` — environment recipes (`pyqcu-env-*`), backend internals, solver
  tuning, release/tag process. Read the matching `skills/pyqcu-env-*/SKILL.md`
  before running native or DCU/GPU jobs on a cluster.
* `logs/` — current task logs and phase reports. Archived reports are read
  from git tags (`git show <tag>:<path>`), not from the working tree.
* `pyqcu/testing/` — integration, performance, QUDA, and HPC suites plus the
  production workers. It is excluded from the wheel; installed users do not
  have this package.
* `docs/ORGANIZATION.md` — the repository's file-classification rules.

## Deprecated paths

Strict-MG (`StrictMultigrid`, `StrictMultigridCache`) is de facto deprecated:
the interface and historical regressions remain, construction emits
`StrictMultigridDeprecationWarning`, and new work must not target it. The
qcu-mg outer solvers `ca-gcr`, `bicgstab*` (including BiCGStabL), and `cg` are
also deprecated as **multigrid outer solvers** and emit
`DeprecatedOuterSolverWarning`; the production outer solver is FGMRES. The
standalone native BiCGStab whole solve is a separate, supported path.
