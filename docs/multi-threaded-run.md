# Multi-threaded run

SSCE supports multithreaded execution of an optimization algorithm, allowing concurrent execution of
multiple threads within a single run. This is useful for algorithms that can take advantage of
parallelism provided by the SSCE environment. To enable multithreaded execution, use the
`--algThreads` option when executing an optimization algorithm. For example:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p PFO --seq 2EWH --algThreads 1 --nfesLmt 1000000
Run 1 ssce_n0_PFO_jDE                               10.367013 sec

$ ./ssce -r1 -a jDE --Np 1200 -p PFO --seq 2EWH --algThreads 12 --nfesLmt 1000000
Run 1 ssce_n0_PFO_jDE                               1.805217 sec
```

In this example, we run the `jDE` algorithm on the `PFO` problem with a population size of 1200 and
a maximum number of function evaluations of 1,000,000. The first command runs the algorithm with a
single thread, while the second command runs it with 12 threads. Multithreaded execution
significantly reduces the total execution time from approximately 10.4 seconds to 1.8 seconds,
demonstrating the performance benefits of using multiple threads for optimization algorithms that
can take advantage of parallelism.

In the following example, multithreaded execution with the same runtime budget can also provide
better solution quality, as indicated by the best fitness (`bfitness`) value obtained from the runs:

```bash
$ ./ssce -r1 -a jDE --Np 1200 -p PFO --seq 2EWH --algThreads 1 --runtimeLmt 10
Run 1 ssce_n0_PFO_jDE                               10.004217 sec
$ zcat ssce_n0_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness' 
-6.711876905141995

$ ./ssce -r1 -a jDE --Np 1200 -p PFO --seq 2EWH --algThreads 12 --runtimeLmt 10
Run 1 ssce_n0_PFO_jDE                               10.000566 sec
$ zcat ssce_n0_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness' 
-49.407688271493186
```
