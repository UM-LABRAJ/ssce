# Multi-threaded runs

SSCE supports multi-threaded execution of multiple runs of an optimization algorithm, allowing for
concurrent execution of multiple independent runs. This is particularly useful for stochastic
optimization algorithms, where multiple runs are often needed to obtain statistically significant
results.

To enable multi-threaded runs, you can use the `--threads` option when executing an optimization
algorithm. For example:

```bash
$ time ./ssce -r12 -a jDE -p LJC --threads 12 --runtimeLmt 1
Run 2 ssce_n0_LJC_jDE                                1.001310 sec
Run 9 ssce_n0_LJC_jDE                                1.001062 sec
Run 3 ssce_n0_LJC_jDE                                1.001388 sec
Run 7 ssce_n0_LJC_jDE                                1.001266 sec
Run 11 ssce_n0_LJC_jDE                                1.000922 sec
Run 6 ssce_n0_LJC_jDE                                1.001395 sec
Run 5 ssce_n0_LJC_jDE                                1.001437 sec
Run 4 ssce_n0_LJC_jDE                                1.001593 sec
Run 8 ssce_n0_LJC_jDE                                1.001508 sec
Run 12 ssce_n0_LJC_jDE                                1.001073 sec
Run 10 ssce_n0_LJC_jDE                                1.001299 sec
Run 1 ssce_n0_LJC_jDE                                1.001876 sec

real    0m1,506s
user    0m11,815s
sys     0m0,102s
```

In this example, we are running 12 independent runs of the `jDE` algorithm on the `LJC` problem,
with a runtime limit of 1 second for each run. The `--threads 12` option allows all 12 runs to
execute concurrently, significantly reducing the total execution time compared to running them
sequentially. Each run is executed in a separate thread, and the results are printed as they
complete. The total execution time is approximately 1.5 seconds, which is much faster than the 12
seconds it would take to run them sequentially.

For algorithm developers, this is also useful for benchmarking, as it allows rapid execution of
multiple runs to evaluate algorithm performance across different problem instances or parameter
settings. For example, when running the `jDE` algorithm on the `CEC17` benchmark suite, we can
execute multiple runs in parallel to quickly obtain results:

```bash
$ time ./ssce -b -a jDE -p CEC17 --threads 12
Run 3 ssce_n0_CEC17_jDE_fun1_D100                    8.333502 sec
Run 9 ssce_n0_CEC17_jDE_fun1_D100                    8.415955 sec
Run 1 ssce_n0_CEC17_jDE_fun1_D100                    8.582420 sec
Run 4 ssce_n0_CEC17_jDE_fun1_D100                    8.650428 sec
Run 7 ssce_n0_CEC17_jDE_fun1_D100                    8.753276 sec
Run 5 ssce_n0_CEC17_jDE_fun1_D100                    8.785307 sec
Run 2 ssce_n0_CEC17_jDE_fun1_D100                    8.792817 sec
Run 12 ssce_n0_CEC17_jDE_fun1_D100                    8.825731 sec
...
Run 43 ssce_n0_CEC17_jDE_fun30_D10                    0.450989 sec
Run 45 ssce_n0_CEC17_jDE_fun30_D10                    0.314339 sec
Run 46 ssce_n0_CEC17_jDE_fun30_D10                    0.311509 sec
Run 47 ssce_n0_CEC17_jDE_fun30_D10                    0.317600 sec
Run 48 ssce_n0_CEC17_jDE_fun30_D10                    0.317164 sec
Run 49 ssce_n0_CEC17_jDE_fun30_D10                    0.320045 sec
Run 50 ssce_n0_CEC17_jDE_fun30_D10                    0.302854 sec
Run 51 ssce_n0_CEC17_jDE_fun30_D10                    0.293613 sec

real    58m12,549s
user    602m10,645s
sys     0m46,311s
```

In this example, we run 51 independent runs of the `jDE` algorithm on each of the 30 functions and 4
dimensions (10, 30, 50, 100) in the `CEC17` benchmark suite, as specified in the technical report.
The `--threads 12` option allows 12 runs to execute concurrently, which significantly reduces the
total execution time to 58 minutes, while sequential execution would take approximately 12 hours. By
using more concurrent runs, we can perform more evaluations of algorithms or mechanisms and,
therefore, develop better algorithms in a shorter time.

> **Note:** Concurrent runs are not supported with the CUDA evaluator. Combining `--eval cuda` and
> `--threads` greater than 1 is rejected with an error, and so is `-t` with `--threads` greater than
> 1 in builds with CUDA support. See [CUDA evaluation](cuda.md) for details.
