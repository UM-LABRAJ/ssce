# Command‑Line Interface

The command-line interface (CLI) of the Scalable Stochastic Computing Environment (SSCE) is designed
to provide users with a flexible and powerful way to configure and run optimization algorithms. The
CLI is implemented using the **cxxopts** ([GitHub](https://github.com/jarro2783/cxxopts)) library,
which provides a convenient way to parse command-line options and arguments. The CLI supports a wide
range of options for configuring the optimization process, including the number of runs, the
algorithm to use, the problem to optimize, and various parameters for both algorithms and problems.
This allows users to experiment with different configurations and settings without modifying the
source code or creating separate configuration files. The CLI also provides help messages that guide
users on how to use available options and which parameters are required for each algorithm and
problem.

## Basic Usage

To run the SSCE environment, you can use the following command:

```bash
$ ./ssce [OPTION...]
```

The available options can be viewed by running:

```bash
$ ./ssce -h
Scalable Stochastic Computing Environment
Usage:
./ssce [OPTION...]

 Scalable Stochastic Computing Environment options:
  -h, --help         Print help
  -v, --version      Print version
  -i, --info         Print information
  -r, --runs arg     Number of runs (default: 0)
  -a, --alg arg      Algorithm to run (default: "")
  -p, --prob arg     Problem to optimize (default: "")
  -o, --opt arg      Type of optimization (default: rpsobc)
  -f, --first arg    Number of the first run (default: 1)
  -j, --threads arg  Number of threads for parallel execution (default: 1)
  -l, --label arg    Files label (default: ssce)
  -b, --benchmark    Benchmarking (default: 0)
  -c, --config arg   Configuration file (JSON) (default: config.json)
      --mpi arg      MPI mode (run, alg) (default: "")
  -t, --test         Perform test (default: 0)

 Algorithms:
  DE          rpsobc    Differential Evolution
  DE2         rpsobc    Differential Evolution
  jDE         rpsobc    Adaptive Differential Evolution
  PSO         rpsobc    Particle Swarm Optimization
  L-SHADE     rpsobc    SHADE Using Linear Population Size Reduction
  jSO         rpsobc    Algorithm jSO - improved L-SHADE
  jSOwPSM     rpsobc    Algorithm jSOwPSM - jSO with pbest selection mechanism

 Problems:
  Rastrigin   rpsobc    Rastrigin function
  Sphere      rpsobc    Sphere function
  Weierstrass rpsobc    Weierstrass function
  Whitley     rpsobc    Whitley function
  PFO         rpsobc    Protein folding optimization
  LJC         rpsobc    Lennard-Jones Clusters
  CEC13LSGO   rpsobc    CEC Large Scale Global Optimization
  CEC19       rpsobc    CEC Single Objective Bound Constrained Numerical Optimization
  CEC17       rpsobc    CEC Single Objective Bound Constrained Numerical Optimization
```

To see options specific to a particular algorithm or problem, you can run:

```bash
$ ./ssce -h -a ALGORITHM_NAME -p PROBLEM_NAME
```

This will display the help message for the specified algorithm and problem, including any additional
options that can be used to configure them. ALGORITHM_NAME should be replaced with the name of the
algorithm you want to use, and PROBLEM_NAME should be replaced with the name of the problem you want
to optimize. These names can be found in the help message displayed by the first command. If
ALGORITHM_NAME or PROBLEM_NAME is unknown, the available algorithms/problems are listed.

```bash
$ ./ssce -h -a XYZ
Available algorithms (rpsobc): DE jDE PSO L-SHADE jSO jSOwPSM
> Error: Unknown algorithm: XYZ
```

## Configuration File

In addition to command-line options, the SSCE environment also supports configuration through a JSON
file. You can specify the configuration file using the `-c` or `--config` option:

```bash
$ ./ssce -c config.json
```

The configuration file defines all settings, so `-c` cannot be combined with other arguments. To
change a setting, edit the file. For MPI runs, set `mpi` in the `controller` options to `run` or
`alg`:

```bash
$ mpirun -np 4 ./ssce -c config.json
```

The algorithm and the problem are selected with `alg` and `prob` in the `controller` options. The
sections `algorithm` and `problem` contain their options. The `name` in the `info` of each section
must match the selected algorithm or problem; otherwise, the program reports an error. Options that
are not given, or whole sections that are omitted, use the default values. For example, this file is
sufficient for one run:

```json
{
  "controller": { "options": { "alg": "DE", "prob": "Sphere", "runs": 1 } },
  "algorithm": { "info": { "name": "DE" }, "options": { "nfesLmt": 100000 } }
}
```

The configuration file can contain various parameters for algorithms, problems, and general
settings. The structure of the configuration file can be customized to suit your needs. You can
create a configuration file with a CLI command and then modify it to include specific parameters for
the algorithm and problem you want to use. Here is an example of a configuration file
**ssce_LJC_jDE_config.json** generated by the command
`./ssce -r1 -a jDE -p LJC --nfesLmt 100000`.

```json
{
  "algorithm": {
    "info": {
      "Paper": "J. Brest, S. Greiner, B. Bošković, M. Mernik and V. Žumer, Self-Adapting Control Parameters in Differential Evolution: A Comparative Study on Numerical Benchmark Problems, in IEEE Transactions on Evolutionary Computation, vol. 10, no. 6, pp. 646-657, Dec. 2006, doi: 10.1109/TEVC.2006.872133.",
      "description": "Adaptive Differential Evolution",
      "name": "jDE",
      "type": "rpsobc"
    },
    "options": {
      "Np": 100,
      "algThreads": 1,
      "bkt": false,
      "init": [],
      "log": 0,
      "mpiSync": 0.5,
      "nfesLmt": 100000,
      "runtimeLmt": 4294967295,
      "samplingFit": [],
      "samplingNFEs": [],
      "strategy": [],
      "tfitness": -1.7976931348623157e308
    }
  },
  "controller": {
    "info": {
      "CUDA device 1": "NVIDIA GeForce RTX 3060",
      "CUDA version": "13.1.115",
      "MPI version": "3.1",
      "NLOHMANN_JSON": "3.12.0",
      "build date": "May 19 2026",
      "build type": "Release",
      "command": "./ssce -r1 -a jDE -p LJC --nfesLmt 100000 ",
      "compiler": "GNU_13.3.0",
      "cxxopts": "3.3.1",
      "launch date": "2026-05-21",
      "name": "Scalable Stochastic Computing Environment",
      "version": "0.0.0"
    },
    "options": {
      "alg": "jDE",
      "benchmark": false,
      "config": "config.json",
      "first": 1,
      "label": "ssce_LJC_jDE",
      "mpi": "",
      "opt": "rpsobc",
      "prob": "LJC",
      "runs": 1,
      "test": false,
      "threads": 1
    }
  },
  "problem": {
    "info": {
      "description": "Lennard-Jones Clusters",
      "name": "LJC",
      "paper": "David J. Wales and Jonathan P. K. Doye, Global Optimization by Basin-Hopping and the Lowest Energy Structures of Lennard-Jones Clusters Containing up to 110 Atoms, The Journal of Physical Chemistry A 1997 101 (28), 5111-5116, doi: 10.1021/jp970984n",
      "type": "rpsobc"
    },
    "options": {
      "N": 3,
      "chunk": 0,
      "cudaMode": "block",
      "epsilon": 1e-8,
      "eval": "cpu",
      "gpus": [0]
    }
  }
}
```

## Solving Optimization Problems

To solve an optimization problem using the SSCE environment, you can specify the algorithm and
problem you want to use through the command-line options or the configuration file. For example, to
solve the Lennard-Jones Clusters (LJC) problem using the jDE algorithm, you can run:

```bash
$ ./ssce -r1 -a jDE -p LJC --nfesLmt 1000000 --runtimeLmt 60
Run 1 ssce_LJC_jDE                 0.083509 sec
```

This command will run the jDE algorithm on the LJC problem for 1 run with a maximum of 1,000,000
function evaluations and within the time limit of 60 seconds. You can adjust the parameters as
needed to suit your specific optimization task. For example, you can increase the number of runs,
change the algorithm or problem, or specify additional parameters for the algorithm and problem.

The search can start from a known solution given with `--init`, for example `--init 0.5,-1,2`. The
number of values must match the problem dimension and each value must be within the bounds of the
problem; otherwise, the run is rejected with an error.

### Concurrent Runs

The SSCE environment supports parallel execution of optimization runs. You can specify the number of
concurrent runs with the `-j` or `--threads` option. For example, to perform 10 runs of the jDE
algorithm on the LJC problem using 4 threads, you can run:

```bash
$ time ./ssce -r10 -a jDE -p LJC --runtimeLmt 1 -j 4
Run 1 ssce_LJC_jDE                                   1.000262 sec
Run 2 ssce_LJC_jDE                                   1.000281 sec
Run 3 ssce_LJC_jDE                                   1.000180 sec
Run 4 ssce_LJC_jDE                                   1.001415 sec
Run 5 ssce_LJC_jDE                                   1.000167 sec
Run 6 ssce_LJC_jDE                                   1.000168 sec
Run 7 ssce_LJC_jDE                                   1.000124 sec
Run 8 ssce_LJC_jDE                                   1.000117 sec
Run 9 ssce_LJC_jDE                                   1.000195 sec
Run 10 ssce_LJC_jDE                                   1.000491 sec

real    0m3,527s
user    0m10,022s
sys     0m0,095s
```

This allows you to efficiently utilize your computational resources and complete the optimization
process faster. In this example, 10 runs of the jDE algorithm on the LJC problem are performed using
4 threads, which means that up to 4 runs can be executed concurrently. The total time taken for all
runs is approximately 3.5 seconds, while the user time (the total CPU time used by all threads) is
approximately 10 seconds.

## Parallel Algorithms

In addition to concurrent runs, the SSCE environment also supports parallel execution of algorithms.
Some algorithms are designed to take advantage of parallel computing, and you can specify the number
of threads to use for parallel execution with the `--algThreads` option. For example, to run the jDE
algorithm on the LJC problem using 4 threads for parallel execution, you can run:

```bash
$ ./ssce -r1 -a jDE -p LJC --runtimeLmt 60 --algThreads 4
```

## Evaluation on GPU

If the problem implementation supports GPU acceleration, you can specify that the evaluation should
be performed on GPU (`--eval cuda`). For example, to run the jDE algorithm on the LJC problem using
only 1 GPU (`--gpus 0`) for evaluation, with chunk size of 10 (`--chunk 10`) and evaluation mode
block (`--cudaMode block`), you can run:

```bash
$ ./ssce -r1 -a jDE -p LJC --nfesLmt 1000000 --eval cuda --cudaMode block --gpus 0 --chunk 10
Run 1 ssce_LJC_jDE                                   0.327961 sec
```

With more algorithm threads, the GPU and CPU can be used simultaneously. For example, to run the jDE
algorithm on the LJC problem using 4 threads for parallel execution and GPU for evaluation, you can
run:

```bash
$ ./ssce -r1 -a jDE -p LJC --nfesLmt 1000000 --algThreads 4 --eval cuda
Run 1 ssce_LJC_jDE                                   0.487598 sec
```

This allows you to further speed up the optimization process by leveraging both CPU and GPU
resources. In the case of more GPU devices, you can specify multiple GPU devices for evaluation with
the `--gpus` option. Each thread will use the specified GPU devices in a round-robin manner.

### Distributed Execution

The environment also supports distributed execution using MPI. If you have multiple nodes available,
you can run the SSCE environment in distributed mode by launching it with `mpirun` or `mpiexec`. For
example, to run the jDE algorithm on the LJC problem using 4 nodes, you can run:

```bash
$ mpirun -n 4 ./ssce -r1 -a jDE -p LJC  --nfesLmt 1000000 --mpi alg
Run 1 n0_ssce_LJC_jDE                                0.521901 sec
Run 1 n1_ssce_LJC_jDE                                0.500229 sec
Run 1 n2_ssce_LJC_jDE                                0.516059 sec
Run 1 n3_ssce_LJC_jDE                                0.504317 sec
```

Each process uses a different random seed, and with `--strategy rand1,best1` the processes can also
use different strategies. The best-found solution is distributed between the processes. The
distributed solution replaces the most similar solution in the population according to the Euclidean
distance. This allows you to efficiently utilize multiple nodes and further speed up the
optimization process.

When several processes are launched, `--mpi alg` or `--mpi run` is required. Without it, the processes
would overwrite each other's files, so the program reports an error.

It is also possible to distribute runs. For example, to perform 10 runs of the jDE algorithm on the
LJC problem using 4 nodes in distributed mode, you can run:

```bash
$ mpirun -n 4 ./ssce -r10 -a jDE -p LJC --nfesLmt 1000000 --mpi run
Run 3 n3_ssce_LJC_jDE                                0.081887 sec
Run 2 n1_ssce_LJC_jDE                                0.082133 sec
Run 4 n0_ssce_LJC_jDE                                0.082584 sec
Run 1 n2_ssce_LJC_jDE                                0.082647 sec
Run 5 n3_ssce_LJC_jDE                                0.085443 sec
Run 6 n2_ssce_LJC_jDE                                0.086459 sec
Run 7 n0_ssce_LJC_jDE                                0.088465 sec
Run 10 n0_ssce_LJC_jDE                                0.081842 sec
Run 8 n1_ssce_LJC_jDE                                0.082304 sec
Run 9 n2_ssce_LJC_jDE                                0.083001 sec
```

Each node will perform a portion of the runs. This allows you to efficiently utilize multiple nodes
and complete the optimization process faster when performing a large number of runs.

## Benchmarking and Testing

The environment also provides options for benchmarking and testing. You can enable benchmarking with
the `-b` or `--benchmark` option, and you can enable testing with the `-t` or `--test` option. The
options `--runs`, `--benchmark`, and `--test` cannot be combined. For example, to run the jDE
algorithm on the CEC13LSGO benchmark, you can run:

```bash
$ ./ssce -b -a jDE -p CEC13LSGO --threads 12
Run 7 ssce_CEC13LSGO_jDE_fun1                        116.395485 sec
Run 12 ssce_CEC13LSGO_jDE_fun1                        117.016375 sec
Run 3 ssce_CEC13LSGO_jDE_fun1                        117.664570 sec
Run 6 ssce_CEC13LSGO_jDE_fun1                        118.000484 sec
Run 8 ssce_CEC13LSGO_jDE_fun1                        118.138422 sec
Run 9 ssce_CEC13LSGO_jDE_fun1                        118.259410 sec
Run 2 ssce_CEC13LSGO_jDE_fun1                        118.741595 sec
Run 4 ssce_CEC13LSGO_jDE_fun1                        118.759611 sec
Run 10 ssce_CEC13LSGO_jDE_fun1                        119.170255 sec
Run 5 ssce_CEC13LSGO_jDE_fun1                        119.329478 sec
Run 1 ssce_CEC13LSGO_jDE_fun1                        119.629682 sec
Run 11 ssce_CEC13LSGO_jDE_fun1                        121.264138 sec
...
```

The results are also saved as defined in the technical report.

You can also run tests to verify the correctness of the problem/algorithm implementation. If any test
fails, the exit code is 1.

```bash
$ ./ssce -t
Rastrigin           PASSED
Sphere              PASSED
Weierstrass         PASSED
Whitley             PASSED
PFO                 PASSED
LJC                 PASSED
CEC13LSGO           PASSED
CEC19               PASSED
CEC17               PASSED
Run 1 ssce_DE_Weierstrass_D5                         0.039741 sec PASSED
Run 1 ssce_DE_Weierstrass_D5_CUDA_thread             0.012428 sec PASSED
Run 1 ssce_DE_Weierstrass_D5_CUDA_warp               0.012622 sec PASSED
Run 1 ssce_DE_Weierstrass_D5_CUDA_block              0.013439 sec PASSED
...
```

## Output Files

The environment generates output files for each run, which contain the results of the optimization
process. The output files are named according to the specified label and contain information about
the algorithm, problem, and results. For example, if you run the jDE algorithm on the LJC problem,
the output file will be named `ssce_LJC_jDE_run1.json.gz` for the first run,
`ssce_LJC_jDE_run2.json.gz` for the second run, and so on. The output files are saved in JSON format
and contain information about the best solution found, the fitness value, the number of function
evaluations, and other relevant data.

```bash
$ ./ssce -r1 -a jDE -p LJC --nfesLmt 1000000 --log 1
```

File `ssce_LJC_jDE_run1.json.gz`:

```json
[
  {"bfitness":-0.0001291668494375112,"bnfes":1,"bruntime":0.00014663800000000001,"nfes":1,"runtime":0.00014663800000000001,"speed":6819,"target":false,"tfitness":-1.7976931348623157e+308},
  {"bfitness":-0.0026844756732246817,"bnfes":2,"bruntime":0.000169321,"nfes":2,"runtime":0.000169321,"speed":11811,"target":false,"tfitness":-1.7976931348623157e+308},
  {"bfitness":-0.5615531000327652,"bnfes":3,"bruntime":0.00018269600000000001,"nfes":3,"runtime":0.00018269600000000001,"speed":16420,"target":false,"tfitness":-1.7976931348623157e+308},
  {"bfitness":-1.0303282001560656,"bnfes":11,"bruntime":0.000193997,"nfes":11,"runtime":0.000193997,"speed":56701,"target":false,"tfitness":-1.7976931348623157e+308},
  {"bfitness":-2.695064785629336,"bnfes":422,"bruntime":0.000247138,"nfes":422,"runtime":0.000247138,"speed":1707548,"target":false,"tfitness":-1.7976931348623157e+308},
  {"bfitness":-2.700984017128839,"bnfes":4048,"bruntime":0.0006213050000000001,"nfes":4048,"runtime":0.0006213050000000001,"speed":6515318,"target":false,"tfitness":-1.7976931348623157e+308},
...
```

You can use these output files for further analysis, visualization, or benchmarking of the
optimization results. The summary of all runs is stored in the `ssce_LJC_jDE_runs.json.gz` file,
while the run configuration is stored in the `ssce_LJC_jDE_config.json` file. The names of output
files can be customized by changing the label specified with the `-l` or `--label` option. For
example, to change the label to `my_run`, you can run:

```bash
$ ./ssce -r1 -a jDE -p LJC --nfesLmt 1000000 --log 1 -l my_run
```

The log level can be adjusted with the `--log` option. For example, to enable logging of each run,
you can run:

```bash
./ssce -r1 -a jDE -p LJC --runtimeLmt 60 --log 1
```

The value of the `--log` option can be set to one of the following levels, where each level also
includes the output of the lower ones:

- `0`: Basic logging (only summarization and configuration files)
- `1`: Logging for each run
- `2`: Logging the whole best solution (`bsolution`) in summarization file
- `3`: Logging the whole best solution in each entry of the run files

In the case of large-scale optimization problems and logging the whole best solution, the output
files can become very large. In such cases, it is recommended to use a lower log level or to adjust
the logging settings to avoid generating excessively large output files.
