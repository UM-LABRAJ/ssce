# Unified framework for algorithms and problems

SSCE provides a unified framework for defining optimization problems and algorithms. This design
allows users to easily implement new algorithms and problems while leveraging the same underlying
infrastructure for execution and analysis.

## Algorithm Implementation

To implement a new algorithm for real-parameter single-objective bound-constrained optimization
(rpsobc) in the SSCE environment, a dedicated class must be derived from
`ssce::core::rpsobc::algorithm`, which serves as the base class. In the following, we demonstrate
how to implement the Differential Evolution (DE) algorithm. This example can serve as a template for
implementing additional algorithms in the future. For parallel execution, it is recommended to use
two populations: one to store the current solutions and another to store the trial solutions. This
design provides a clear separation between source and destination populations and helps prevent race
conditions during parallel computing.

### Constructor and Object Lifecycle

In the constructor, we define the algorithm name and description. The name is used to select the
algorithm from the command line, while the description appears in the help message. The constructor
also initializes algorithm parameters with default values. A copy constructor is required to support
polymorphic cloning. All algorithm parameters must be copied; otherwise, the cloned instance may
behave incorrectly. The destructor can be defaulted. The `clone` method creates a new algorithm
instance via the copy constructor.

```c++
 de::de() : algorithm("DE", "Differential Evolution"), Np(100), F(0.5), Cr(0.9) {
     add_info();
 }

de::de(const de& d) : algorithm(d), Np(d.Np), F(d.F), Cr(d.Cr), strategy(d.strategy) {
     add_info();
 }

de::~de() override = default;

std::unique_ptr<core::algorithm> de::clone() const override { return std::make_unique<de>(*this); }

void de::add_info() {
    interface::add_info("Paper 1", std::string("R. Storn and K. Price, Differential evolution—A simple and ") +
                                       "efficient  heuristic for global optimization over continuous spaces " +
                                       "J. Global Optimiz., vol. 11, pp. 341-359, 1997.");
    interface::add_info("Paper 2", std::string("K. Price and R. Storn, Differential evolution: A simple ") +
                                       "evolution strategy for fast optimization, Dr. Dobb's J. Software " +
                                       "Tools, vol. 22, no. 4, pp. 18-24, Apr. 1997.");
}
```

### Command-Line Parameters

The `register_options` method registers command-line parameters using `add_option`. In the case of
DE, options include general algorithm parameters and the following specific parameters:

- Population size (Np),
- Scaling factor (F),
- Crossover rate (Cr).

```c++
void de::register_options(cxxopts::Options& options) {
    algorithm::register_options(options);
    add_option(options, "Np", "Population size", Np, "100");
    add_option(options, "F,sF", "Scaling factor", F, "0.5");
    add_option(options, "Cr", "Crossover factor", Cr, "0.9");
}
```

### Initialization Phase

The `init` method is invoked before execution begins. It initializes both populations and any
auxiliary data structures. Here, populations are resized according to the configured population size
and the dimensionality of the optimization problem. If the population size may change during
optimization, sufficient memory must be allocated in advance to avoid reallocation during runtime.
For `std::vector`, this is achieved by calling `reserve` to allocate memory for the maximum expected
size and then calling `resize` to adjust the active size without triggering reallocation. The active
size must be less than or equal to the reserved capacity. This ensures memory stability and prevents
performance penalties or pointer invalidation. The `ssce::core::rpsobc::algorithm::initialize`
method must be called first to initialize the problem. Some problems set their dimensionality at
this point, so `get_D()` must not be used before this call. The `initialize_evaluator` method must
be called next to create the evaluator. Its parameter is the maximum population size, which can
depend on `get_D()` and is used to determine the chunk size. The `init` method
of each population is then called to set up internal data structures and prepare for execution. The
parameters passed to the population's `init` method include the maximum population size, problem
dimensionality, chunk size for parallel processing, and the number of threads. The number of threads
and chunk size determine how the population is divided among threads for parallel processing. These
can be configured based on the problem and available hardware to optimize performance. The final
values are determined in `ssce::core::rpsobc::algorithm::initialize_evaluator`; therefore, it is important to
call this method before initializing the populations.

```c++
void de::init() {
    initialize();
    initialize_evaluator(Np);
    pop.init(Np, get_D(), get_chunk(), get_num_threads());
    trial.init(Np, get_D(), get_chunk(), get_num_threads());
}
```

### Main Execution Method

The `main` method implements the optimization logic. Each thread executes this method independently.
The thread ID (`tid`) is used to determine which portion of the population the thread processes.
Each thread maintains its own random number generator for stochastic operations. The `first_pop`
method initializes solutions randomly. It also evaluates solutions and injects the initial solution
into the population if provided in CLI. In this example, we implement the `rand/1/bin` strategy of
DE. The `rand1` method generates and evaluates trial vectors while the `selection` method determines
which individuals survive to the next generation based on fitness.

The optimization loop is structured to enable parallel execution. Therefore, each function within
the loop must be designed to support concurrent execution by multiple threads. The `next_iteration`
method determines whether a new iteration should execute. This method typically checks for
termination conditions such as reaching a maximum number of iterations, achieving a target fitness
value, or exhausting the allowed number of function evaluations.

```c++
void de::main(std::mt19937& rng, const size_t tid) {
    first_pop(pop, rng, tid);
    while (next_iteration()) {
        rand1(rng, tid);
        selection(tid);
    }
}
```

### Asynchronous Evaluation

Evaluation of solutions is a critical component of the optimization process. The `async_eval` method
is used to evaluate a batch of solutions asynchronously. This allows the optimization algorithm to
continue processing while waiting for evaluation results, improving overall efficiency. The
`sync_eval` method is called after initiating asynchronous evaluations to ensure that all
evaluations are completed before proceeding to the next step in the optimization loop. This
synchronization is crucial to maintain the integrity of the optimization process, as it ensures that
the fitness values are available for selection and other operations that depend on them.

Asynchronous evaluation is particularly beneficial when using GPU acceleration, as it allows the CPU
to perform other tasks while the GPU is processing the fitness evaluations. For this purpose, the
population is divided into chunks, and each chunk is evaluated asynchronously. This design allows
for better utilization of both CPU and GPU resources.

In a distributed execution environment, the `sync_eval` method may also involve communication
between nodes to exchange the best fitness value and corresponding solution. This ensures that all
nodes have access to the best solution found so far, which can be used to guide the optimization
process across the distributed system.

```c++
void de::rand1(std::mt19937& rng, const size_t tid) {
    const size_t D = get_D();
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2, i3;
    // Iterate over the assigned chunks for the current thread and generate trial vectors in those chunks.
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            do { i1 = disNp(rng); } while (i1 == i);
            do { i2 = disNp(rng); } while (i2 == i || i2 == i1);
            do { i3 = disNp(rng); } while (i3 == i || i3 == i2 || i3 == i1);
            const size_t jrand = disD(rng);
            double* t = trial.ind(i);
            const double* p = pop.ind(i);
            const double* p1 = pop.ind(i1);
            const double* p2 = pop.ind(i2);
            const double* p3 = pop.ind(i3);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < Cr || jrand == j) {
                    t[j] = p1[j] + F * (p2[j] - p3[j]);
                    if (t[j] < get_min(j)) t[j] = get_min(j);
                    else if (t[j] > get_max(j)) t[j] = get_max(j);
                } else t[j] = p[j];
            }
        }
        async_eval(trial,start,end,tid); // Asynchronously evaluate the trial solutions for the current chunk.
    }
    sync_eval(trial, tid);  // Wait for all asynchronous evaluations to complete before proceeding to selection.
}
```

## Problem Implementation

To implement a new optimization problem, a class must be derived from `ssce::core::rpsobc::problem`.
The following example demonstrates how to implement the Sphere function, which is a common benchmark
problem in optimization.

### Constructor and Object Lifecycle

In the constructor, we define the problem name and description. The name is used to select the
problem from the command line, while the description appears in the help message. The constructor
also initializes problem parameters with default values. A copy constructor is required to support
polymorphic cloning. All problem parameters must be copied; otherwise, the cloned instance may
behave incorrectly. The destructor can be defaulted. The `clone` method creates a new problem
instance via the copy constructor.

```c++
rastrigin::rastrigin() : ssce::core::rpsobc::problem("Rastrigin", "Rastrigin function") {}

rastrigin::rastrigin(const rastrigin &r) : problem(r) {}

rastrigin::~rastrigin() override = default;

std::unique_ptr<core::problem> rastrigin::clone() const override {
    return std::make_unique<rastrigin>(*this);
}
```

### Command-Line Parameters

The `register_options` method registers command-line parameters using `add_option`. In the case of
Rastrigin function, options include general problem parameters and the following specific parameter:

- Problem dimension (D),

```c++
void rastrigin::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    register_D(options, "10");
}
```

### Initialization Phase

The `init` method is invoked before execution begins. It initializes the problem configuration,
including setting the fitness value for the best-known solution and defining the search space
boundaries. The `ssce::core::problem::init` method must be called to set up the problem
configuration and prepare for execution. The `set_bkt_fitness` method is used to set the fitness
value of the best-known solution, which can be used for benchmarking and analysis purposes. The
`set_min` and `set_max` methods define the lower and upper bounds of the search space for each
dimension.

```c++
void rastrigin::init() {
    core::problem::init();
    set_bkt_fitness(0);
    set_min(std::vector(get_D(), -5.12));
    set_max(std::vector(get_D(), 5.12));
}
```

### Benchmarking

The `benchmark` method generates a set of runs for benchmarking the algorithm on the problem. In
this example, we create runs for different problem dimensions (D) ranging from 10 to 100 in
increments of 10. For each dimension, we create 100 runs with different random seeds. Each run
consists of a cloned instance of the problem and a cloned instance of the algorithm, along with
metadata such as the run ID and a label indicating the problem dimension. The cloned instances
ensure that each run is independent and can be executed in parallel without interference. The
`set_bkt` method is called to enable stopping condition which allows the optimization process to
terminate when the best-known solution is reached. The `set_nfes_lmt` method is used to set a limit
on the number of function evaluations for each run. The generated runs are stored in the `to_do`
vector, which can be processed by the benchmarking framework to execute the runs and collect results
for analysis.

```c++
void rastrigin::benchmark(std::shared_ptr<core::algorithm> alg,
    std::vector<run_t> &to_do) const {
    for (size_t d = 10; d <= 100; d += 10) {
        for (size_t run = 1; run <= 100; run++) {
            auto a = alg->clone();
            auto p = this->clone();
            a->set_bkt();
            a->set_nfes_lmt(10000000);
            p->set_D(d);
            to_do.emplace_back(run_t{run, std::move(p), std::move(a), "D" + std::to_string(d), {}});
        }
    }
}
```

### Testing

The `test` method is used to verify the correctness of the problem implementation. It creates a
population of test solutions with known fitness values and evaluates them using both CPU and GPU (if
available) implementations. The results are compared against the expected fitness values to ensure
that the evaluation is correct. The `invalidate_fitness` method is called before each evaluation, so
that an evaluator that does not write fitness values is detected. If any discrepancies are found, an error message is printed
indicating which test case failed. The method returns `true` if all tests pass successfully, and
`false` otherwise. This method is called during the testing phase which is triggered with CLI flag
`-t` or `--test`.

```c++
bool rastrigin::test() const {
    constexpr size_t Np = 10, D = 10, num_threads = 1, tid = 0;
    const auto prob = clone();
    prob->set_D(D);
    prob->init();
    core::rpsobc::population pop1;
    pop1.init(Np, D, Np, num_threads);

    pop1.load(0, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0);
    pop1.load(1, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 10);
    pop1.load(2, {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 202.5);
    pop1.load(3, {1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, 5);
    pop1.load(4, {0.12, -0.08, 0.05, -0.11, 0.03, 0.07, -0.02, 0.09, -0.04, 0.01}, 9.88128113895678);
    pop1.load(5, {-0.20, 0.15, -0.10, 0.05, -0.07, 0.12, 0.08, -0.03, 0.06, -0.09}, 20.8796022061223);

    core::rpsobc::population pop2(pop1);

    core::rpsobc::evaluator::cpu cpu(dynamic_cast<problem &>(*prob), num_threads, Np);
    pop2.invalidate_fitness();
    cpu.async_evaluate(pop2, 0, pop2.size(), tid);
    cpu.wait_for_evaluation(tid);

    bool passed = true;

    if (!pop1.app_equal(pop2)) {
        std::cerr << get_name() << " CPU FAILED" << std::endl;
        passed = false;
    }

#ifdef  SSCE_CUDA_VERSION
    for (auto mode = gpu_mode_t::thread; mode <= gpu_mode_t::block;
    mode = static_cast<gpu_mode_t>(static_cast<int>(mode) + 1)) {
        prob->set_gpu_mode(mode);
        core::rpsobc::evaluator::cuda cuda(dynamic_cast<problem &>(*prob), num_threads, Np, {0});
        pop2.invalidate_fitness();
        cuda.async_evaluate(pop2, 0, pop2.size(), tid);
        cuda.wait_for_evaluation(tid);
        if (!pop1.app_equal(pop2)) {
            std::cerr << get_name() << " CUDA " << gpu_mode_to_string(mode) << " FAILED " << std::endl;
            passed = false;
        }
    }
#endif

    return passed;
}
```

### Evaluating Solutions

The `cpu_evaluate` method computes the fitness value of a solution on the CPU. The Rastrigin
function is defined as: \[f(x) = 10D + \\sum\_{j=1}^{D} \\left(x_j^2 - 10 \\cos(2\\pi x_j)\\right)\]
where (D) is the dimensionality of the problem and (x_j) is the (j)-th component of the solution
vector. This implementation is used for CPU evaluation, while the CUDA evaluation is implemented in
separate kernel functions to leverage GPU parallelism.

```c++
double rastrigin::cpu_evaluate(const double x[]) const {
    constexpr double TWO_PI = 2.0 * std::numbers::pi;
    double sum = 0.0;
    for (size_t j = 0; j < get_D(); j++) sum += x[j] * x[j] - 10 * std::cos(TWO_PI * x[j]);
    return static_cast<double>(10 * get_D()) + sum;
}
```

The CUDA evaluation is implemented in three different kernel functions to support various GPU
execution modes:

- `cuda_rastrigin_thread`: Each thread evaluates one solution independently.
- `cuda_rastrigin_warp`: Each warp evaluates one solution.
- `cuda_rastrigin_block`: Each block evaluates one solution.

The `warp_reduce_sum` function is a utility function used to perform a reduction within a warp to
sum the contributions from different threads efficiently using warp shuffle operations.

```c++
__inline__ __device__ double warp_reduce_sum(double val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

__global__ void cuda_rastrigin_thread(const double* __restrict__ x, double* __restrict__ f,
                                      const unsigned int n, const unsigned int D) {
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
    constexpr double TWO_PI = 2.0 * std::numbers::pi;
    double sum = 0.0;
    for (unsigned int k = 0; k < D; ++k) sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);
    f[idx] = 10.0 * D + sum;
}

__global__ void cuda_rastrigin_warp(const double* __restrict__ x, double* __restrict__ f,
                                    const unsigned int n, const unsigned int D) {
    const unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int idx = global_tid >> 5;
    if (idx >= n) return;
    const unsigned int lane = threadIdx.x & 31;
    const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
    constexpr double TWO_PI = 2.0 * std::numbers::pi;
    double sum = 0.0;
    for (unsigned int k = lane; k < D; k += 32) sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);
    sum = warp_reduce_sum(sum);
    if (lane == 0) f[idx] = 10.0 * D + sum;
}

__global__ void cuda_rastrigin_block(const double* __restrict__ x, double* __restrict__ f,
                                     const unsigned int D) {
    extern __shared__ double sdata[];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31;
    const unsigned int warp = tid >> 5;
    const double *__restrict__ sol = x + static_cast<size_t>(blockIdx.x) * D;
    constexpr double TWO_PI = 2.0 * std::numbers::pi;

    double sum = 0.0;
    for (unsigned int k = tid; k < D; k += blockDim.x)
        sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);

    sum = warp_reduce_sum(sum);
    if (lane == 0) sdata[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = (lane < (blockDim.x + 31) / 32) ? sdata[lane] : 0.0;
        sum = warp_reduce_sum(sum);
        if (lane == 0) f[blockIdx.x] = 10.0 * D + sum;
    }
}
```

The `cuda_evaluate` method selects the appropriate kernel based on the configured GPU execution mode
and launches it with the appropriate grid and block dimensions. The kernels compute the fitness
values for the solutions in parallel on the GPU and store the results in the output array `d_f`.

```c++
void rastrigin::cuda_evaluate(const double* d_x, double* d_f, const size_t n, cudaStream_t stream) const {
    if (n == 0) return;
    switch (get_gpu_mode()) {
        case gpu_mode_t::thread: {
            constexpr unsigned int threads = 256;
            const unsigned int blocks = ((n + threads - 1) / threads);
            cuda_rastrigin_thread<<<blocks, threads, 0, stream>>>(d_x, d_f, n,get_D());
            break;
        }
        case gpu_mode_t::warp: {
            constexpr unsigned int threads = 128;
            constexpr unsigned int warps_per_block = threads / 32;
            const unsigned int blocks = ((n + warps_per_block - 1) / warps_per_block);
            cuda_rastrigin_warp<<<blocks, threads, 0, stream>>>(d_x, d_f, n, get_D());
            break;
        }
        case gpu_mode_t::block: {
            unsigned int threads = 32;
            while (threads < get_D() && threads < 256) threads <<= 1;
            const size_t shared = ((threads + 31) / 32) * sizeof(double);
            cuda_rastrigin_block<<<n, threads, shared, stream>>>(d_x, d_f, get_D());
            break;
        }
        default: throw std::invalid_argument("Invalid GPU evaluation mode");
    }
}
```
