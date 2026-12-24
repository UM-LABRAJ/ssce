# CUDA evaluation

SSCE supports CUDA acceleration for fitness evaluation, allowing significantly faster solution
evaluation on compatible NVIDIA GPUs. To enable CUDA evaluation, you can use the `--eval cuda`
option when executing an optimization algorithm. For example:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 1 --nfesLmt 100000000
Run 1 ssce_Weierstrass_jDE                          243.575284 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 1 --nfesLmt 100000000 --eval cuda
Run 1 ssce_Weierstrass_jDE                          28.072623 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 1 --nfesLmt 100000000 --eval cuda --chunk 50
Run 1 ssce_Weierstrass_jDE                          23.327543 sec
```

In this example, we run the `jDE` algorithm on the `Weierstrass` problem with a population size of
1200 and a maximum number of function evaluations of 100,000,000. The first command runs the
algorithm without CUDA acceleration, while the second and third commands run it with CUDA
acceleration. The CUDA evaluation significantly reduces the total execution time from approximately
243.6 seconds to around 28 seconds with a single thread, and further down to around 23.3 seconds
with a chunk size of 50, demonstrating the performance benefits of using CUDA for fitness evaluation
on compatible NVIDIA GPUs.

The combination of multi-threaded execution and CUDA evaluation further reduces the total execution
time, as shown in the following example:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000
Run 1 ssce_Weierstrass_jDE                          39.444034 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000 --eval cuda
Run 1 ssce_Weierstrass_jDE                          22.451044 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000 --eval cuda --chunk 50
Run 1 ssce_Weierstrass_jDE                          22.053096 sec
```

The time was reduced from approximately 39.4 seconds to around 22 seconds, demonstrating the
significant performance benefits of using both multi-threading and CUDA for optimization algorithms
that can take advantage of parallelism provided by the SSCE environment.

CUDA evaluation can be further optimized by using different CUDA execution modes, such as `thread`,
`warp` or `block`, which can provide additional performance benefits depending on the specific
problem and algorithm being used. For example:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000 --eval cuda --chunk 50 --cudaMode thread
Run 1 ssce_Weierstrass_jDE                          23.331023 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000 --eval cuda --chunk 50 --cudaMode warp
Run 1 ssce_Weierstrass_jDE                          22.620440 sec

$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass --algThreads 12 --nfesLmt 100000000 --eval cuda --chunk 50 --cudaMode block
Run 1 ssce_Weierstrass_jDE                          22.053096 sec
```

In this example, the best performance was achieved with the `block` CUDA execution mode, which
provided the lowest execution time of around 22 seconds. The optimal CUDA execution mode may vary
depending on the specific hardware, problem, and algorithm being used. It is recommended to
experiment with different numbers of threads, modes, and chunk sizes to find the best performance
for your specific use case.

> **Note:** In the modes `block` and `warp`, the problem `LJC` stores the coordinates of all atoms in
> shared memory, which limits the size of the cluster. On GPUs with 48 KB of shared memory per block,
> the limit is 1706 atoms with `block` and 2037 atoms with `warp`. A larger cluster is rejected with an
> error. The mode `thread` does not have this limit.

With the same runtime budget, CUDA evaluation can also provide better solution quality, as indicated
by the best fitness (`bfitness`) value obtained from the runs:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass -D 1000 --algThreads 1 --runtimeLmt 30
Run 1 ssce_Weierstrass_jDE                          30.303233 sec
$ zcat ssce_Weierstrass_jDE_runs.json.gz | jq -r '.[0].bfitness' 
1515.9515076940572
$ zcat ssce_Weierstrass_jDE_runs.json.gz | jq -r '.[0].speed'
3750


$ ./ssce -r1 -a jDE --Np 1200 -p Weierstrass -D 1000 --algThreads 12 --runtimeLmt 30 --eval cuda --chunk 50 --cudaMode block
Run 1 ssce_Weierstrass_jDE                          30.003232 sec
$ zcat ssce_Weierstrass_jDE_runs.json.gz | jq -r '.[0].bfitness' 
0.4598494652491354
$ zcat ssce_Weierstrass_jDE_runs.json.gz | jq -r '.[0].speed' 
191620
```

Here, the evaluation speed is much higher with CUDA. The single-threaded CPU evaluation achieved a
speed of 3750 evaluations per second, while CUDA evaluation achieved a speed of 191620 evaluations
per second. This means that the CUDA evaluation is approximately 51 times faster than the CPU
evaluation in this case. The significantly higher speed of evaluation allows the optimization
algorithm to reach a much better solution quality.

> **Note:** Runs with `--eval cuda` must be executed with `--threads 1` (the default). This applies
> to `-r` and `-b`, and also to tests (`-t`) in builds with CUDA support. Problem constants on the
> GPU are shared by all runs within a process, so concurrent runs could crash or, in benchmarks,
> overwrite each other's data. Such a combination is rejected with an error. Use `--algThreads` for
> parallelism within a run and `--gpus` to select the GPUs.
