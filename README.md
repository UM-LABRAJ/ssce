# Scalable Stochastic Computing Environment (SSCE)

<div align="center">
<img src="images/ssce.png" alt="Scalable Stochastic Computing Environment" width="85%"/>
</div>

---

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)
![CI/CD](https://img.shields.io/badge/CI%2FCD-Pipeline-blue)
![C++](https://img.shields.io/badge/Language-C++-blue)
![CUDA](https://img.shields.io/badge/CUDA-NVIDIA-green)
![MPI](https://img.shields.io/badge/MPI-Message%20Passing%20Interface-green)

**SSCE** is a modular, high-performance environment for rapid development of stochastic optimization
algorithms and their analysis.

It is designed to solve a wide range of optimization problems with a unified interface, while
supporting:

- **CPU execution** with multi-threading support for concurrent runs and intra-run parallelization,
- **CUDA acceleration** for fast fitness evaluation on GPUs,
- **MPI distributed processing** for multi-node execution.

This combination enables significantly faster solution evaluation and makes optimization workflows
scalable to larger problem instances and energy-efficient optimization.  
As a result, SSCE is especially suitable for **HPC and supercomputer environments**, while still
being practical on **personal computers**.

---

## Key capabilities

- Fast experimentation with stochastic solvers through a simple CLI ([Doc](docs/cli.md)).
- Unified framework for algorithms and problems ([Doc](docs/framework.md)).
- Parallel execution at multiple levels:
  - multi-threaded runs (`--threads`, [Doc](docs/multi-threaded-runs.md)),
  - multi-threaded algorithm run (`--algThreads`, [Doc](docs/multi-threaded-run.md)),
  - CUDA evaluation backend (`--eval cuda`, [Doc](docs/cuda.md)),
  - MPI distributed execution,
    - distributed runs (`--mpi run`, [Doc](docs/mpi-runs.md)),
    - distributed algorithm (`--mpi alg`, [Doc](docs/mpi-run.md)).
- Reproducibility and analysis support via JSON outputs ([Doc](docs/outputs.md)):
  - `<label>_config.json`
  - `<label>_runs.json.gz`
  - per-run log files when `--log` is enabled.
- Benchmarking (`--benchmark`, [Doc](docs/benchmarking.md)).

### Real Parameters Single Objective Bound Constrained optimization problems (`rpsobc`)

#### Algorithms

- Differential evolution (DE),
  - R. Storn & K. Price, _Differential Evolution – A simple and efficient heuristic for global
    optimization_, J. Global Optimization, 11:341–359, 1997.
  - K. Price & R. Storn, _A simple evolution strategy for fast optimization_, Dr. Dobb’s Journal,
    22(4):18–24, 1997.
- DE2, simplified DE that does not require the selected individuals to be distinct,
- jDE,
  - J. Brest, S. Greiner, B. Bošković, M. Mernik & V. Žumer, _Self-Adapting Control Parameters in
    Differential Evolution_, IEEE TEVC, 10(6):646–657, 2006. doi: 10.1109/TEVC.2006.872133.
- Particle swarm optimization (PSO),
  - J. Kennedy & R. Eberhart, _Particle Swarm Optimization_, ICNN’95, pp. 1942–1948, 1995. doi:
    10.1109/ICNN.1995.488968.
  - D. Wang, D. Tan & L. Liu, _Particle swarm optimization algorithm: an overview_, Soft Computing
    22:387–408, 2018. doi: 10.1007/s00500-016-2474-6.
- L-SHADE
  - R. Tanabe & A. S. Fukunaga, _Improving the search performance of SHADE using linear population
    size reduction_, CEC 2014, pp. 1658–1665. doi: 10.1109/CEC.2014.6900380,
- jSO
  - J. Brest, M. S. Maučec & B. Bošković, _Algorithm jSO_, CEC 2017, pp. 1311–1318. doi:
    10.1109/CEC.2017.7969456,
- jSOwPSM
  - J. Popič, B. Bošković & J. Brest, _Improving mutation strategies in differential evolution with
    a new pbest selection mechanism_, Applied Soft Computing, vol. 185, 2025. doi:
    10.1016/j.asoc.2025.113978

#### Problems

- Rastrigin ([Wiki](https://en.wikipedia.org/wiki/Rastrigin_function)),
- Sphere ([Wiki](https://en.wikipedia.org/wiki/Sphere_function)),
- Weierstrass ([Wiki](https://en.wikipedia.org/wiki/Weierstrass_function)),
- Protein Folding Optimization (PFO),
  - Stillinger, F.H., Head-Gordon, T., Hirshfeld, C.L., 1993. Toy model for protein folding. Phys.
    Rev. E 48, 1469–1477. doi:10.1103/PhysRevE.48.1469.
- Lennard-Jones Clusters (LJC),
  - David J. Wales and Jonathan P. K. Doye, Global Optimization by Basin-Hopping and the Lowest
    Energy Structures of Lennard-Jones Clusters Containing up to 110 Atoms, The Journal of Physical
    Chemistry A 1997 101 (28), 5111-5116, doi: 10.1021/jp970984n,
    [Jonathan Doye](https://doye.chem.ox.ac.uk/jon/structures/LJ.html)
- CEC13LSGO,
  - X. Li, K. Tang, M. Omidvar, Z. Yang and K. Qin, Benchmark Functions for the CEC'2013 Special
    Session and Competition on Large Scale Global Optimization, Technical Report, Evolutionary
    Computation and Machine Learning Group, RMIT University, Australia, 2013,
    [GitHub](https://github.com/dmolina/cec2013lsgo)
- CEC17,
  - N. H. Awad, M. Z. Ali, B. Y. Q. J. J. Liang, and P. N. Suganthan, Problem Definitions and
    Evaluation Criteria for the CEC 2017 Special Session and Competition on Single Objective Bound
    Constrained Real-Parameter Numerical Optimization, Nanyang Technological University, Singapore,
    Tech. Rep., November 2016, [GitHub](https://github.com/P-N-Suganthan/CEC2017-BoundContrained)
- CEC 2019
  - Price, K. V., et al. Problem definitions and evaluation criteria for the 100-digit challenge
    special session and competition on single objective numerical optimization. Technical report.
    Singapore: Nanyang Technological University, 2018,
    [GitHub](https://github.com/P-N-Suganthan/CEC2019)

---

## Build

### Requirements

- **Required:** CMake (3.18 or newer), C++20 compiler (e.g., GCC), zlib
- **Optional:** MPI toolchain/runtime, NVIDIA CUDA Toolkit, Doxygen

### Build steps

```bash
git submodule update --init --recursive
mkdir -p build
cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/path/to/install
cmake --build . -j
ctest
cmake --install .
```

The CEC problems read their data files from `<CMAKE_INSTALL_PREFIX>/share/ssce`. To use data from
another location, set the environment variable `SSCE_DATA_DIR`. For example, to run the program before
installation, execute the following in the `build` directory:

```bash
SSCE_DATA_DIR=share/ssce ./ssce -r1 -a jDE -p CEC17 --nfesLmt 10000
```

### Optional build switches

```bash
cmake .. -DUSE_MPI=ON -DUSE_CUDA=ON
```

You can disable either backend if needed:

```bash
cmake .. -DUSE_MPI=OFF -DUSE_CUDA=OFF
```

---

## Quick start

Show available options, algorithms, and problems:

```bash
./build/ssce -h
```

Run 2 CPU runs of DE on Sphere in 1000 dimensions:

```bash
./build/ssce -r 2 -p Sphere -D 1000 -a DE --algThreads 12 --runtimeLmt 3 --log 1
```

Run on CUDA evaluator (if built with CUDA):

```bash
./build/ssce -r 2 -p Sphere -D 1000 -a DE --eval cuda --cudaMode block --gpus 0 --algThreads 12 --chunk 10
```

Run with MPI distribution (if built with MPI):

```bash
mpirun -np 4 ./build/ssce -r 40 -p Sphere -D 1000 -a DE --mpi run
```

or distributed algorithm synchronization mode:

```bash
mpirun -np 4 ./build/ssce -r 4 -p Sphere -D 1000 -a DE --mpi alg --mpiSync 0.5
```

Benchmarking with L-SHADE on CEC13LSGO problems by running 12 concurrent runs to reduce total
benchmarking time:

```bash
./build/ssce -b -p CEC13LSGO -a L-SHADE --threads 12
```

---

## CLI notes

- Controller-level parallelism:
  - `--threads` controls concurrent run execution.
- Algorithm-level parallelism:
  - `--algThreads` controls worker threads used inside an algorithm run.
- Stopping conditions:
  - `--runtimeLmt` (seconds),
  - `--nfesLmt` (max function evaluations),
  - `--tfitness` (target fitness value to reach).
  - `--bkt` (best-known target fitness value to reach).
- Configuration:
  - `--config config.json` loads JSON configuration,
  - each run also writes a resolved `<label>_config.json`.
- CUDA evaluation:
  - `--eval cuda` enables CUDA evaluation backend,
  - `--cudaMode` selects between `block`, `warp` and `thread` evaluation modes,
  - `--gpus` specifies GPU device IDs to use,
  - `--chunk` controls chunk size for CUDA evaluation.
- MPI distribution:
  - `--mpi run` distributes runs across MPI processes,
  - `--mpi alg` distributes algorithm execution across MPI processes with synchronization controlled
    by `--mpiSync`.
  - `--mpiSync` sets the synchronization period in seconds in distributed algorithm mode (0 =
    synchronize after every population evaluation, 1.0 = synchronize every second).
  - In distributed algorithm mode, `--nfesLmt` and `--runtimeLmt` apply to each process
    ([Doc](docs/mpi-run.md)).

## Implementation illustration

Problem implementation is illustrated with the Sphere function, which is a common benchmark in
optimization.

```c++
class sphere final : public ssce::core::rpsobc::problem {
    void init() {
        core::problem::init();
        set_bkt_fitness(0);
        set_min(std::vector(get_D(), -100.0));
        set_max(std::vector(get_D(), 100.0));
    }

    double sphere::cpu_evaluate(const double x[]) const {
        double sum = 0.0;
        for (size_t j = 0; j < get_D(); j++) sum += x[j] * x[j];
        return sum;
    }

    void cuda_evaluate(const double* d_x, double* d_f, const size_t n, cudaStream_t stream) const {
      ...
    }
};
```

Algorithm implementation is illustrated with the differential evolution algorithm.

```c++
class de final : public ssce::core::rpsobc::algorithm {
  public:
    // Default constructor defines the name and description of the algorithm
    de() : algorithm("DE", "Differential Evolution"), Np(100), F(0.5), Cr(0.9) { }

    // Register command-line options
    void register_options(cxxopts::Options& options) override {
        algorithm::register_options(options);
        add_option(options, "Np", "Population size", Np, "100");
        add_option(options, "F,sF", "Scaling factor", F, "0.5");
      add_option(options, "Cr", "Crossover factor", Cr, "0.9");
    }

    // Optimization strategy
    void rand1(std::mt19937& rng, const size_t tid) {
        ...
        // For each chunk of the population assigned to the current thread,
        // generate and evaluate trial solutions
        for (const auto [start, end] : trial.get_chunks(tid)) {
            for (size_t i = start; i < end; i++) {
                do { i1 = disNp(rng); } while (i1 == i);
                do { i2 = disNp(rng); } while (i2 == i || i2 == i1);
                do { i3 = disNp(rng); } while (i3 == i || i3 == i2 || i3 == i1);
                const size_t jrand = disD(rng);
                for (size_t j = 0; j < D; j++) {
                    if (dis01(rng) < Cr || jrand == j) {
                        trial[j] = p1[j] + F * (p2[j] - p3[j]);
                        if (trial[j] < get_min(j)) trial[j] = get_min(j);
                        else if (trial[j] > get_max(j)) trial[j] = get_max(j);
                   } else trial[j] = p[j];
                }
            }
            // Asynchronous evaluation of the trial solutions in the current chunk
            async_eval(trial,start,end,tid);
        }
        // Wait for all evaluations to complete
        sync_eval(trial, tid);
    }

    // Function of a single thread of the algorithm
    void main(std::mt19937& rng, const size_t tid) override {
        first_pop(pop, rng, tid);
        while (next_iteration()) {
            rand1(rng, tid);
            selection(tid);
        }
    }
};
```

---

## Repository structure

- `src/` — SSCE source code
- `data/` — problem data files
- `docs/` — documentation files
- `external/` — third-party dependencies (submodules)
- `CMakeLists.txt` — build configuration
- `Doxyfile` — API documentation configuration

## Documentation

Documentation is available in the [`docs`](docs/README.md) directory.

## License

This project is licensed under **GNU GPL v3**. See `LICENSE`.

### Components:

- Command‑line parsing uses the **cxxopts** library
  ([GitHub](https://github.com/jarro2783/cxxopts)), licensed under the **MIT License**, which is
  compatible with GPL‑3.0.
- JSON parsing is provided by the **nlohmann/json** library
  ([GitHub](https://github.com/nlohmann/json)), licensed under the **MIT License**, also compatible
  with GPL‑3.0.
- **CEC13LSGO** problems ([GitHub](https://github.com/dmolina/cec2013lsgo)), licensed under the
  _GPL‑3.0_.
- Permission to reimplement and redistribute **CEC17**
  ([GitHub](https://github.com/P-N-Suganthan/CEC2017-BoundContrained)) and **CEC19**
  ([GitHub](https://github.com/P-N-Suganthan/CEC2019)) problems under **GPL-3.0** has been granted
  by Prof. P.-N. Suganthan.
- The implementation of the **L‑SHADE** algorithm is based on the work of
  [Ryoji Tanabe](https://ryojitanabe.github.io/). He granted permission to publish a modified
  version of the algorithm under the **GPL‑3.0** license.

---
## Publications
```
Bošković, B., Pšeničnik, B., Popič, J., Brest, A., & Brest, J. (2026).
Scalable environment for parallel population-based optimization. arXiv.
https://arxiv.org/abs/2612.20673
```


---

## Meta / Topics

- **License**: ![GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)
- **Programming Language**: ![C++](https://img.shields.io/badge/Language-C++-blue)
  ![CUDA](https://img.shields.io/badge/CUDA-NVIDIA-green)
- **Platforms**: Linux
- **Version**: ![Version](https://img.shields.io/badge/version-1.0.0-blue)

---
