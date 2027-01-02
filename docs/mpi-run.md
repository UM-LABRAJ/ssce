# MPI distributed run

SSCE supports distributed execution of a single run of an optimization algorithm across multiple nodes using MPI. 

To enable MPI distributed execution of a single run, you can use the `--mpi alg` option when executing an optimization
algorithm. For example:

```bash
$ ./ssce -r1 -p PFO -a jDE --seq 2EWH --runtimeLmt 10
Run 1 ssce_PFO_jDE                                  10.001959 sec 
$ zcat ssce_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness'
-51.71655453324225

$ mpirun -np 4 ./ssce -r1 -p PFO -a jDE --seq 2EWH --runtimeLmt 10 --mpi alg --log 1
Run 1 n0_ssce_PFO_jDE                               10.024393 sec 
Run 1 n2_ssce_PFO_jDE                               10.024378 sec 
Run 1 n1_ssce_PFO_jDE                               10.024392 sec 
Run 1 n3_ssce_PFO_jDE                               10.024376 sec

$ zcat n0_ssce_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness'
-52.473730108857055
$ zcat n1_ssce_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness'
-52.374276649519594
$ zcat n2_ssce_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness'
-54.14900051003049
$ zcat n3_ssce_PFO_jDE_runs.json.gz | jq -r '.[0].bfitness'
-53.08577297914857
```
In this example, we are running a single run of the `jDE` algorithm on the `PFO` problem, with a 
runtime limit of 10 seconds. The first command runs the algorithm sequentially, while the second 
command runs it in parallel using MPI with 4 processes. The MPI distributed execution allows us to
utilize multiple nodes to perform the optimization, which can lead to better results. The best 
found solution is distributed across the processes, and each process uses a different random seed. This
is the reason why the best fitness value found by the MPI execution is better than the sequential
execution.

With DE, DE2, and jDE, the processes can also use different strategies. If several strategies are given
with `--strategy`, for example `--strategy rand1,best1`, they are assigned to the processes in turn.
By default, all processes use `rand1`.

## Synchronization and stopping conditions

The `--mpiSync` option sets the synchronization period in seconds (default 0.5). With `--mpiSync 0`,
processes synchronize after every population evaluation. At each synchronization, processes exchange
the best solution and check whether the run should stop.

- **`--nfesLmt` and `--runtimeLmt` apply to each process**, exactly as in a run without MPI. For
  example, 4 processes with `--nfesLmt 1000000` perform about 4000000 evaluations in total. Take this
  into account when comparing results with a run without MPI. The number of evaluations of each
  process is reported as `nfes` in its results.
- **A process that reaches its limit waits for the others.** It stops evaluating solutions but still
  takes part in the synchronization until all processes finish. Its reported `runtime` and `speed` do
  not include the waiting time.
- **Reaching the target fitness stops all processes** at the next synchronization.
- **All processes start each run together.** A process that is ready earlier waits for the others
  before its time measurement starts, so `runtime` and `--runtimeLmt` do not include this waiting.

Algorithm developers do not need to handle MPI: `get_nfes()` and `get_nfes_lmt()` have the same
meaning with and without it.

> **Note:** Concurrent runs are not supported with `--mpi alg`, because MPI communication of different
> runs would be mixed. Combining it with `--threads` greater than 1 is rejected with an error. Use
> `--algThreads` for parallelism within a run, or `--mpi run` to distribute independent runs.
