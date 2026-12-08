# SSCE: Scalable Stochastic Computing Environment

**SSCE** is a modular, high-performance environment for rapid development of stochastic optimization
algorithms and their analysis.

It is designed to solve a wide range of optimization problems with a unified interface, while
supporting:

- **CPU execution** with multi-threading support for concurrent runs and intra-run parallelization,
- **CUDA acceleration** for fast fitness evaluation on GPUs,
- **MPI distributed processing** for multi-node execution.

This combination enables significantly faster solution evaluation and makes optimization workflows
scalable to larger problem instances and energy-efficient optimization. As a result, SSCE is
especially suitable for **HPC and supercomputer environments**, while still being practical on
**personal computers**.

## Key capabilities

- [Fast experimentation with stochastic solvers through a powerful CLI](cli.md).
- [Unified framework for algorithms and problems](framework.md).
- Parallel execution at multiple levels:
  - [multi-threaded runs](multi-threaded-runs.md),
  - [multi-threaded algorithm run](multi-threaded-run.md).
- [CUDA evaluation](cuda.md),
- MPI distributed execution,
  - [distributed runs](mpi-runs.md),
  - [distributed algorithm](mpi-run.md).
- [JSON outputs](outputs.md),
- [Benchmarking](benchmarking.md).
