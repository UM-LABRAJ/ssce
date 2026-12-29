# Benchmarking

Benchmarking is designed to measure the performance of algorithms when solving specific problems. It
involves running a series of executions to evaluate aspects such as evaluation speed, convergence
speed, and robustness. The collected results can then be used to compare algorithms.

The `--benchmark` (`-b`) flag can be used to run benchmarks on a specific problem or a set of
problems. For example, the following command runs a benchmark on the `CEC13LSGO` problem suite:

```bash
$ ./ssce -b -p CEC13LSGO -a jDE --threads 12
Run 3 ssce_CEC13LSGO_jDE_fun1                       110.732650 sec
Run 7 ssce_CEC13LSGO_jDE_fun1                       111.003462 sec
Run 5 ssce_CEC13LSGO_jDE_fun1                       111.395467 sec
...
```

In this case, 25 runs are performed for each of the 15 problems defined in the CEC technical report.
This allows algorithm developers to evaluate performance on a standardized set of problems and make
fair comparisons with other algorithms. They also do not need to know implementation details of the
benchmarking workflow, as this is handled by the framework and problem (benchmark) developers.

## Settings defined by the benchmark

A benchmark defines its own runs and stopping conditions, so that the results of different algorithms
are comparable. These settings **replace the values given on the command line or in the configuration
file without a warning**. For example, the limit in the following command has no effect, and each run
uses the limit of the benchmark (10,000,000 evaluations):

```bash
$ ./ssce -b -p Sphere -a jDE --nfesLmt 100
```

| Problem                                 | Instances                   | Runs per instance | `--nfesLmt`               | Stops at the best-known fitness |
| --------------------------------------- | --------------------------- | ----------------- | ------------------------- | ------------------------------- |
| Sphere, Rastrigin, Weierstrass, Whitley | D = 10, 20, ..., 100        | 100               | 10,000,000                | yes                             |
| LJC                                     | N = 2, 3, ..., 9            | 100               | 10,000,000                | yes                             |
| PFO                                     | all built-in sequences      | 51                | 200,000 × sequence length | only with `--bkt`               |
| CEC13LSGO                               | 15 functions                | 25                | 3,000,000                 | no                              |
| CEC17                                   | 30 functions, 4 dimensions  | 51                | 10,000 × D                | no                              |
| CEC19                                   | 10 functions                | 50                | not set by the benchmark  | yes                             |

- **CEC17** uses the dimensions 10, 30, 50, and 100.
- **Instance options**, such as `-D`, `-N`, `--fun`, and `--seq`, are replaced as well.
- **Logging:** the LJC, PFO, and CEC benchmarks set `--log 1`. The CEC benchmarks also set the
  sampling, with `--samplingNFEs` for CEC13LSGO and CEC17 and with `--samplingFit` for CEC19.
- **`--epsilon`** is set to 1e-8 for CEC13LSGO and CEC17, and to 1e-9 for CEC19.
- **`--runtimeLmt`** is not changed by any benchmark, so it can be used to additionally limit the
  duration of each run.
- **CEC19** has no limit on the number of evaluations. Use `--nfesLmt` or `--runtimeLmt`, otherwise a
  run that does not reach the target never ends.
- **Algorithm options**, such as `--Np` and `--algThreads`, are used as given.

> **Note:** The file `<label>_config.json` contains the given values and not those set by the
> benchmark. The number of evaluations actually performed in each run is reported as `nfes` in the
> results.

To perform runs with your own limits, use `--runs` (`-r`) instead of `--benchmark`.
