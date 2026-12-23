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
