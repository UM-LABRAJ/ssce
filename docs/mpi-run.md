# MPI distributed run

SSCE supports distributed execution of a single run of an optimization algorithm across multiple nodes using MPI. 

To enable MPI distributed execution of a single run, you can use the `--mpi alg` option when executing an optimization
algorithm. For example:

```bash
$ ./ssce -r1 -p PFO -a jDE -runtimeLmt 10
Run 1 ssce_n0_PFO_jDE                               10.001959 sec 
$ jq -r '.[0].bfitness' ssce_n0_PFO_jDE_runs.json 
-51.71655453324225

$ mpirun -np 4 ./ssce -r1 -p PFO -a jDE --seq 2EWH --runtimeLmt 10 --mpi alg --log 1
Run 1 ssce_n0_PFO_jDE                               10.024393 sec 
Run 1 ssce_n2_PFO_jDE                               10.024378 sec 
Run 1 ssce_n1_PFO_jDE                               10.024392 sec 
Run 1 ssce_n3_PFO_jDE                               10.024376 sec

$ jq -r '.[0].bfitness' ssce_n0_PFO_jDE_runs.json 
-52.473730108857055
$ jq -r '.[0].bfitness' ssce_n1_PFO_jDE_runs.json 
-52.374276649519594
$ jq -r '.[0].bfitness' ssce_n2_PFO_jDE_runs.json 
-54.14900051003049
$ jq -r '.[0].bfitness' ssce_n3_PFO_jDE_runs.json 
-53.08577297914857
```
In this example, we are running a single run of the `jDE` algorithm on the `PFO` problem, with a 
runtime limit of 10 seconds. The first command runs the algorithm sequentially, while the second 
command runs it in parallel using MPI with 4 processes. The MPI distributed execution allows us to
utilize multiple nodes to perform the optimization, which can lead to better results. The best 
found solution is distributed across multiple processes and each node has its own optimization 
strategy. This is the reason why the best fitness value found by the MPI execution is better than 
the sequential execution.