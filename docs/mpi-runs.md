# MPI distributed runs

SSCE supports distributed execution of multiple runs of an optimization algorithm across multiple
nodes using MPI. This is particularly useful for stochastic optimization algorithms, where multiple
runs are often needed to obtain better results.

To enable MPI distributed runs, you can use the `--mpi run` option when executing an optimization
algorithm. For example:

```bash
$ time ./ssce -r10 -a jDE -p Weierstrass --nfesLmt 1000000
Run 1 ssce_Weierstrass_jDE                          2.466717 sec
Run 2 ssce_Weierstrass_jDE                          2.436432 sec
Run 3 ssce_Weierstrass_jDE                          2.412293 sec
Run 4 ssce_Weierstrass_jDE                          2.398194 sec
Run 5 ssce_Weierstrass_jDE                          2.391658 sec
Run 6 ssce_Weierstrass_jDE                          2.465799 sec
Run 7 ssce_Weierstrass_jDE                          2.486325 sec
Run 8 ssce_Weierstrass_jDE                          2.390453 sec
Run 9 ssce_Weierstrass_jDE                          2.392025 sec
Run 10 ssce_Weierstrass_jDE                          2.475949 sec

real    0m24,889s
user    0m24,319s
sys     0m0,097s

$ time mpirun -np 6 ./ssce -r10 -a jDE -p Weierstrass --nfesLmt 1000000 --mpi run
Run 1 n3_ssce_Weierstrass_jDE                       3.851812 sec
Run 3 n5_ssce_Weierstrass_jDE                       3.899757 sec
Run 2 n1_ssce_Weierstrass_jDE                       3.903622 sec
Run 4 n4_ssce_Weierstrass_jDE                       3.982216 sec
Run 5 n0_ssce_Weierstrass_jDE                       4.114628 sec
Run 7 n3_ssce_Weierstrass_jDE                       2.522172 sec
Run 8 n0_ssce_Weierstrass_jDE                       2.522742 sec
Run 6 n2_ssce_Weierstrass_jDE                       2.530778 sec
Run 10 n1_ssce_Weierstrass_jDE                       2.447169 sec
Run 9 n5_ssce_Weierstrass_jDE                       2.449872 sec

real    0m9,869s
user    0m44,391s
sys     0m0,833s
```

In this example, we run 10 independent runs of the `jDE` algorithm on the `Weierstrass` problem,
with a maximum number of function evaluations of 1,000,000. The first command runs the algorithm
sequentially, while the second command runs it in parallel using MPI with 6 processes. MPI
distributed execution significantly reduces the total execution time from approximately 24.9 seconds
to around 9.9 seconds, demonstrating the performance benefits of using MPI for optimization
algorithms that can take advantage of distributed computing resources provided by the SSCE
environment.

We can also combine MPI distributed execution with multi-threaded execution and evaluation on CUDA
to further reduce the total execution time, as shown in the following example:

```bash
$ time mpirun -np 6 ./ssce -r10 -a jDE -p Weierstrass --nfesLmt 1000000 --mpi run --algThreads 2
Run 1 n2_ssce_Weierstrass_jDE                       2.068891 sec
Run 4 n1_ssce_Weierstrass_jDE                       2.105023 sec
Run 6 n0_ssce_Weierstrass_jDE                       2.162786 sec
Run 5 n5_ssce_Weierstrass_jDE                       2.164938 sec
Run 2 n3_ssce_Weierstrass_jDE                       2.175039 sec
Run 3 n4_ssce_Weierstrass_jDE                       2.182672 sec
Run 7 n2_ssce_Weierstrass_jDE                       1.984924 sec
Run 8 n1_ssce_Weierstrass_jDE                       2.005014 sec
Run 9 n0_ssce_Weierstrass_jDE                       2.030972 sec
Run 10 n5_ssce_Weierstrass_jDE                       2.520407 sec

real    0m7,562s
user    0m44,226s
sys     0m2,228s

$ time mpirun -np 6 ./ssce -r10 -a jDE -p Weierstrass --nfesLmt 1000000 --mpi run --algThreads 2 --eval cuda
Run 1 n5_ssce_Weierstrass_jDE                       1.973938 sec
Run 2 n0_ssce_Weierstrass_jDE                       1.977186 sec
Run 4 n0_ssce_Weierstrass_jDE                       1.597480 sec
Run 3 n3_ssce_Weierstrass_jDE                       2.218099 sec
Run 8 n0_ssce_Weierstrass_jDE                       3.667198 sec
Run 5 n5_ssce_Weierstrass_jDE                       3.668060 sec
Run 6 n2_ssce_Weierstrass_jDE                       3.914621 sec
Run 7 n1_ssce_Weierstrass_jDE                       3.916269 sec
Run 10 n3_ssce_Weierstrass_jDE                       1.941265 sec
Run 9 n4_ssce_Weierstrass_jDE                       1.965026 sec

real    0m10,134s
user    1m10,393s
sys     0m3,589s
```

In this example, the combination of MPI distributed execution with multi-threaded execution and CUDA
evaluation is performed on a single computer with one GPU. This is why the execution time is not
reduced compared to the previous example, as the GPU is shared among all processes and threads,
which can lead to reduced performance. However, when running on a cluster with multiple nodes and
multiple GPUs, the combination of MPI distributed execution with multi-threaded execution and CUDA
evaluation can provide significant performance benefits.
