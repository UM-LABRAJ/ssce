/**
 * @author      Borko Bošković
 * @file        controller.cpp (borko.boskovic@um.si)
 * @copyright   (c) 2026
 *
 * This file is part of Scalable Stochastic Computing Environment.
 *
 * Scalable Stochastic Computing Environment is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 3 as published by the Free Software
 * Foundation.
 *
 * Scalable Stochastic Computing Environment is distributed in the hope that it will be useful, but
 * WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE. See the GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "controller.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <ssce/version.h>
#include <thread>

#ifdef SSCE_CUDA_VERSION
#include <cuda_runtime.h>
#endif

namespace ssce::core {

std::string config_value_to_option_string(const nlohmann::json &value) {
    if (value.is_string())
        return value.get<std::string>();
    return value.dump();
}

#ifdef USE_MPI
namespace {
void mpi_check(const int rc, const char *where) {
    if (rc == MPI_SUCCESS)
        return;
    char err[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(rc, err, &len);
    throw std::runtime_error(std::string(where) + ": " + std::string(err, len));
}
} // namespace

bool controller::mpi_take_run_index(size_t &run_idx) {
    std::unique_lock<std::mutex> lock(mpi_dispatch_mutex);
    if (mpi_run_queue.empty()) {
        // This worker is idle: tell the dispatcher it needs an index.
        ++mpi_idle_workers;
        mpi_refill_cv.notify_one();
        mpi_dispatch_cv.wait(lock, [this] {
            return !mpi_run_queue.empty() || mpi_dispatch_done || mpi_dispatch_error != nullptr;
        });
        --mpi_idle_workers;
    }

    if (mpi_dispatch_error)
        std::rethrow_exception(mpi_dispatch_error);
    if (mpi_run_queue.empty())
        return false;

    run_idx = mpi_run_queue.front();
    mpi_run_queue.pop_front();
    // The index may have been fetched for a worker that is still waiting; let the dispatcher
    // re-check whether another one is needed.
    mpi_refill_cv.notify_one();
    return true;
}

void controller::mpi_dispatch_loop() {
    try {
        constexpr size_t max_chunk = 16;
        constexpr std::chrono::milliseconds progress_period{10};

        while (true) {
            // Fetch only as many indices as there are idle workers without a queued index, so
            // the remaining indices stay in the shared counter for idle nodes.
            size_t chunk_size = 1;
            {
                std::unique_lock<std::mutex> lock(mpi_dispatch_mutex);
                const auto ready = [&] {
                    return mpi_idle_workers > mpi_run_queue.size() || mpi_workers_done;
                };
                if (node_rank == 0) {
                    // The shared counter is on this node. Without hardware RMA support (e.g., over
                    // TCP), requests of other nodes are served only within MPI calls, so MPI must
                    // be called regularly while the workers are busy.
                    while (!mpi_refill_cv.wait_for(lock, progress_period, ready)) {
                        lock.unlock();
                        int flag = 0;
                        mpi_check(MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag,
                                             MPI_STATUS_IGNORE),
                                  "MPI_Iprobe");
                        lock.lock();
                    }
                } else {
                    mpi_refill_cv.wait(lock, ready);
                }
                if (mpi_workers_done)
                    break;
                chunk_size = std::min(mpi_idle_workers - mpi_run_queue.size(), max_chunk);
            }
            const std::uint64_t one_chunk = chunk_size;

            std::uint64_t start_idx_u64 = 0;
            mpi_check(
                MPI_Fetch_and_op(&one_chunk, &start_idx_u64, MPI_UINT64_T, 0, 0, MPI_SUM, win),
                "MPI_Fetch_and_op");
            mpi_check(MPI_Win_flush(0, win), "MPI_Win_flush");

            if (start_idx_u64 > std::numeric_limits<size_t>::max())
                throw std::overflow_error("MPI run index exceeded size_t range");

            const size_t start_idx = static_cast<size_t>(start_idx_u64);
            if (start_idx >= to_do.size())
                break;

            const size_t end_idx = std::min(start_idx + chunk_size, to_do.size());
            {
                std::lock_guard<std::mutex> lock(mpi_dispatch_mutex);
                for (size_t idx = start_idx; idx < end_idx; ++idx)
                    mpi_run_queue.push_back(idx);
            }
            mpi_dispatch_cv.notify_all();
        }

        {
            std::lock_guard<std::mutex> lock(mpi_dispatch_mutex);
            mpi_dispatch_done = true;
        }
        mpi_dispatch_cv.notify_all();
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mpi_dispatch_mutex);
            mpi_dispatch_error = std::current_exception();
            mpi_dispatch_done = true;
        }
        mpi_dispatch_cv.notify_all();
    }
}
#endif

controller::controller(const int argc, char *argv[])
    : interface("Scalable Stochastic Computing Environment"), argc(argc), argv(argv), node_rank(0),
      cli_options(argv[0], "Scalable Stochastic Computing Environment") {
    add_info();
}

controller::~controller() {
#ifdef USE_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Finalize();
#endif
}

#ifdef USE_MPI
void controller::init_mpi() {
    if (!mpi_mode.empty() && mpi_mode != "run" && mpi_mode != "alg")
        throw std::invalid_argument("Parameter mpi must be run or alg, got " + mpi_mode + ".");
    if (mpi_mode == "run" || mpi_mode == "alg") {
        int provided = 0, mpi_ret = 0;
        mpi_ret = MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
        if (mpi_ret != 0)
            throw std::runtime_error("MPI_Init returned nonzero value!");
        mpi_check(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN),
                  "MPI_Comm_set_errhandler");
        if (provided < MPI_THREAD_MULTIPLE)
            throw std::runtime_error(
                "MPI implementation does not provide required MPI_THREAD_MULTIPLE support");
        mpi_ret = MPI_Comm_size(MPI_COMM_WORLD, &num_nodes);
        if (mpi_ret != 0)
            throw std::runtime_error("MPI_Comm_size returned nonzero value!");
        mpi_ret = MPI_Comm_rank(MPI_COMM_WORLD, &node_rank);
        if (mpi_ret != 0)
            throw std::runtime_error("MPI_Comm_rank returned nonzero value!");
        interface::add_info("number of nodes", std::to_string(num_nodes));
        interface::add_info("node number", std::to_string(node_rank));
    }
}
#endif

void controller::check_launcher() const {
#ifdef USE_MPI
    if (num_nodes > 1)
        return;
#endif
    const auto env_value = [](const char *name) {
        const char *value = std::getenv(name);
        return value == nullptr ? 0L : std::strtol(value, nullptr, 10);
    };
    // Number of processes set by Open MPI and by MPICH-based launchers. Launchers based only on PMIx
    // provide the rank, so there the processes other than the first one are detected.
    if (env_value("OMPI_COMM_WORLD_SIZE") <= 1 && env_value("PMI_SIZE") <= 1 &&
        env_value("PMIX_RANK") <= 0)
        return;
    const std::string message =
        "The program was launched as several processes, which would overwrite each other's files; ";
#ifdef USE_MPI
    if (num_nodes == 1)
        throw std::runtime_error(message + "MPI sees only one process, so use the launcher of the "
                                           "MPI library with which the program was built");
    throw std::invalid_argument(message + "use --mpi run or --mpi alg, or launch one process");
#else
    throw std::invalid_argument(message + "this build does not support MPI, so launch one process");
#endif
}

std::string controller::get_file_label() const {
#ifdef USE_MPI
    if (num_nodes > 0)
        return "n" + std::to_string(node_rank) + "_" + label;
#endif
    return label;
}

void controller::add_info() {
    interface::add_info("version", SSCE_VERSION_STRING);
    interface::add_info("build date", __DATE__);
#ifdef NDEBUG
    interface::add_info("build type", "Release");
#else
    interface::add_info("build type", "Debug");
#endif
    interface::add_info("compiler", COMPILER);

    std::string command = std::string(argv[0]) + " ";
    for (int i = 1; i < argc; i++)
        command += std::string(argv[i]) + " ";
    interface::add_info("command", std::string(command));

    auto now = std::chrono::system_clock::now();
    std::time_t now_time_t = std::chrono::system_clock::to_time_t(now);
    std::tm local_tm = *std::localtime(&now_time_t);
    std::ostringstream oss;
    oss << std::put_time(&local_tm, "%Y-%m-%d");
    interface::add_info("launch date", oss.str());

#ifdef SSCE_CUDA_VERSION
    interface::add_info("CUDA version", SSCE_CUDA_VERSION);
    cudaGetDeviceCount(&num_devices);
    for (int i = 0; i < num_devices; i++) {
        cudaDeviceProp prop{};
        if (cudaError_t err = cudaGetDeviceProperties(&prop, i))
            throw std::runtime_error(std::string(cudaGetErrorString(err)));
        interface::add_info("CUDA device " + std::to_string(i + 1), prop.name);
    }
#endif
#ifdef USE_MPI
    // MPI_VERSION is a compile-time constant and MPI_Get_library_version may be called
    // before MPI_Init, so MPI info is available even without --mpi.
    interface::add_info("MPI version",
                        std::to_string(MPI_VERSION) + "." + std::to_string(MPI_SUBVERSION));
    char mpi_lib[MPI_MAX_LIBRARY_VERSION_STRING];
    int mpi_lib_len = 0;
    if (MPI_Get_library_version(mpi_lib, &mpi_lib_len) == MPI_SUCCESS) {
        std::string lib(mpi_lib, mpi_lib_len);
        lib = lib.substr(0, lib.find_first_of(",\n"));
        interface::add_info("MPI library", lib);
    }
#endif
    interface::add_info("cxxopts", std::to_string(cxxopts::version.major) + "." +
                                       std::to_string(cxxopts::version.minor) + "." +
                                       std::to_string(cxxopts::version.patch));

    interface::add_info("NLOHMANN_JSON", std::to_string(NLOHMANN_JSON_VERSION_MAJOR) + "." +
                                             std::to_string(NLOHMANN_JSON_VERSION_MINOR) + "." +
                                             std::to_string(NLOHMANN_JSON_VERSION_PATCH));
}

void controller::register_options(cxxopts::Options &options) {
    options.add_options(get_name())("h,help", "Print help");
    options.add_options(get_name())("v,version", "Print version");
    options.add_options(get_name())("i,info", "Print information");
    add_option(options, "r,runs", "Number of runs", num_runs, "0");
    add_option(options, "a,alg", "Algorithm to run", alg_name);
    add_option(options, "p,prob", "Problem to optimize", prob_name);
    add_option(options, "o,opt", "Type of optimization", opt_type, opt_type);
    add_option(options, "f,first", "Number of the first run", first_run, "1");
    add_option(options, "j,threads", "Number of threads for parallel execution", num_threads, "1");
    add_option(options, "l,label", "Files label", label, "ssce");
    add_option(options, "b,benchmark", "Benchmarking", benchmark, "0");
    add_option(options, "c,config", "Configuration file (JSON)", cfg_file, "config.json");
#ifdef USE_MPI
    add_option(options, "mpi", "MPI mode (run, alg)", mpi_mode, "");
#endif
    add_option(options, "t,test", "Perform test", test, "0");
}

void controller::print_version() { std::cout << "Version: " << SSCE_VERSION_STRING << std::endl; }

void controller::find_problem() {
    prob = nullptr;
    for (const auto &p : prob_list) {
        if (p->get_name() == prob_name && p->get_type() == opt_type) {
            prob = p;
            break;
        }
    }
    if (prob == nullptr && !prob_name.empty()) {
        std::cout << "Available problems (" << opt_type << "): ";
        for (const auto &p : prob_list) {
            if (p->get_type() == opt_type)
                std::cout << p->get_name() << " ";
        }
        std::cout << std::endl;
        throw std::runtime_error("Unknown problem: " + prob_name);
    }
}

void controller::find_algorithm() {
    alg = nullptr;
    for (const auto &a : alg_list) {
        if (a->get_name() == alg_name && a->get_type() == opt_type) {
            alg = a;
            break;
        }
    }
    if (alg == nullptr && !alg_name.empty()) {
        std::cout << "Available algorithms (" << opt_type << "): ";
        for (const auto &a : alg_list) {
            if (a->get_type() == opt_type)
                std::cout << a->get_name() << " ";
        }
        std::cout << std::endl;
        throw std::runtime_error("Unknown algorithm: " + alg_name);
    }
}

void controller::read_config() {
    // Determine config file: prefer command-line option "config" if provided,
    // otherwise fall back to the configured default `cfg_file`.
    std::string file_name;
    if (parse_result.count("config"))
        file_name = parse_result["config"].as<std::string>();
    else
        file_name = cfg_file;
    // Ensure the configuration file exists and is a regular file
    if (std::filesystem::path cfg_path(file_name);
        !std::filesystem::exists(cfg_path) || !std::filesystem::is_regular_file(cfg_path))
        throw std::runtime_error("Config file does not exist or is not a regular file: " +
                                 file_name);

    // The file is plain JSON; gzread() also reads compressed files written by older versions.
    gzFile file = gzopen(file_name.c_str(), "rb");
    if (!file)
        throw std::runtime_error("Cannot open config file: " + file_name);

    std::string content;
    char buffer[4096];

    int bytes = 0;
    while ((bytes = gzread(file, buffer, sizeof(buffer))) > 0)
        content.append(buffer, bytes);
    gzclose(file);

    if (bytes < 0)
        throw std::runtime_error("Error reading config file: " + file_name);

    cfg = nlohmann::json::parse(content);

    if (cfg.contains("controller")) {
        if (const auto &controller_cfg = cfg["controller"]; controller_cfg.contains("options")) {
            const auto &options_cfg = controller_cfg["options"];
            for (auto it = options_cfg.begin(); it != options_cfg.end(); ++it) {
                const std::string &name = it.key();
                std::string value = config_value_to_option_string(it.value());
                set_option(name, value);
            }
        }
    }
    if (cfg.contains("algorithm")) {
        if (const auto &algorithm_cfg = cfg["algorithm"]; algorithm_cfg.contains("info")) {
            const auto &info_cfg = algorithm_cfg["info"];
            alg_name = info_cfg.value("name", alg_name);
            opt_type = info_cfg.value("type", opt_type);
            alg = nullptr;
            find_algorithm();
            if (alg == nullptr)
                throw std::invalid_argument("Unknown algorithm: " + alg_name + " " + opt_type);
            alg->register_options(cli_options);
            if (algorithm_cfg.contains("options")) {
                const auto &options_cfg = algorithm_cfg["options"];
                for (auto it = options_cfg.begin(); it != options_cfg.end(); ++it) {
                    const std::string &name = it.key();
                    std::string value = config_value_to_option_string(it.value());
                    alg->set_option(name, value);
                }
            }
        }
    }
    if (cfg.contains("problem")) {
        if (const auto &problem_cfg = cfg["problem"]; problem_cfg.contains("info")) {
            const auto &info_cfg = problem_cfg["info"];
            prob_name = info_cfg.value("name", prob_name);
            opt_type = info_cfg.value("type", opt_type);
            prob = nullptr;
            find_problem();
            if (prob == nullptr)
                throw std::invalid_argument("Unknown problem: " + prob_name + " " + opt_type);
            prob->register_options(cli_options);
            if (problem_cfg.contains("options")) {
                const auto &options_cfg = problem_cfg["options"];
                for (auto it = options_cfg.begin(); it != options_cfg.end(); ++it) {
                    const std::string &name = it.key();
                    std::string value = config_value_to_option_string(it.value());
                    prob->set_option(name, value);
                }
            }
        }
    }
}

void controller::write_config() const {
    nlohmann::json j_file, j_controller;
    j_controller["info"] = json_info();
    j_controller["options"] = json_options();
    j_file["controller"] = j_controller;
    if (alg != nullptr) {
        nlohmann::json j_alg;
        j_alg["info"] = alg->json_info();
        j_alg["options"] = alg->json_options();
        j_file["algorithm"] = j_alg;
    }
    if (prob != nullptr) {
        nlohmann::json j_prob;
        j_prob["info"] = prob->json_info();
        j_prob["options"] = prob->json_options();
        j_file["problem"] = j_prob;
    }
    const std::string file_name = get_file_label() + "_config.json";
    std::ofstream file(file_name);
    if (!file)
        throw std::runtime_error("Cannot open config file: " + file_name);
    file << j_file.dump(4) << "\n";
    file.close();
    if (!file)
        throw std::runtime_error("Failed to write config file: " + file_name);
}

void controller::parse_options() {
    register_options(cli_options);
    cli_options.allow_unrecognised_options();
    try {
        parse_result = cli_options.parse(argc, argv);
    } catch (const std::exception &e) {
        throw std::invalid_argument(std::string("Failed to parse command-line options: ") +
                                    e.what());
    }

    // The configuration file defines all settings, so other arguments would be ignored.
    if (parse_result.count("config") &&
        (parse_result.arguments().size() > 1 || !parse_result.unmatched().empty()))
        throw std::invalid_argument("Option --config cannot be combined with other arguments; "
                                    "change the settings in the configuration file");

    // If user specified algorithm/problem on the command line, try to find them
    find_algorithm();
    find_problem();

    if (prob != nullptr)
        prob->register_options(cli_options);
    if (alg != nullptr)
        alg->register_options(cli_options);

    try {
        parse_result = cli_options.parse(argc, argv);
    } catch (const std::exception &e) {
        throw std::invalid_argument(
            std::string(
                "Failed to parse command-line options after registering component options: ") +
            e.what());
    }

    if (!parse_result.unmatched().empty())
        throw std::invalid_argument("Invalid parameter: " + parse_result.unmatched()[0]);
    if (prob != nullptr)
        label += "_" + prob_name;
    if (alg != nullptr)
        label += "_" + alg_name;
}

void controller::print_help() const {
    std::cout << cli_options.help() << std::endl;
    std::cout << " Algorithms:" << std::endl << std::left;
    for (const auto &a : alg_list)
        std::cout << "  " << std::setw(12) << a->get_name() << std::setw(10) << a->get_type()
                  << a->get_desc() << std::endl;
    std::cout << std::endl << " Problems:" << std::endl << std::left;
    for (const auto &p : prob_list)
        std::cout << "  " << std::setw(12) << p->get_name() << std::setw(10) << p->get_type()
                  << p->get_desc() << std::endl;
}

void controller::abort_mpi() {
#ifdef USE_MPI
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (initialized)
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
#endif
}

void controller::abort_program(const std::string &message) {
    // The lock is never released, so other threads cannot write results or messages anymore.
    m.lock();
    std::cout << std::flush;
    std::cerr << "> " << message << ", terminating the program" << std::endl;
    // Keep the results of completed runs readable.
    gzputs(gz_file_runs, "\n]\n");
    gzclose(gz_file_runs);
    abort_mpi();
    // Other threads can still be running, so destructors must not be called.
    std::_Exit(EXIT_FAILURE);
}

void controller::thread() {
    try {
        while (true) {
            bool test_result = false;
            size_t run_idx;

#ifdef USE_MPI
            if (mpi_mode == "run" && num_nodes > 1) {
                if (!mpi_take_run_index(run_idx))
                    return;
            } else {
                // Non-MPI path: atomically take next_run under mutex
                {
                    std::lock_guard<std::mutex> lock(m);
                    run_idx = next_idx;
                    next_idx++;
                }
            }
#else
            {
                std::lock_guard lock(m);
                run_idx = next_idx;
                next_idx++;
            }
#endif
            std::chrono::time_point<std::chrono::steady_clock> start_time =
                std::chrono::steady_clock::now();

            if (run_idx >= to_do.size()) {
                return;
            }

            const size_t run = to_do[run_idx].run;
            std::unique_ptr<problem> run_prob = std::move(to_do[run_idx].prob);
            const std::unique_ptr<algorithm> run_alg = std::move(to_do[run_idx].alg);
            std::string run_label = get_file_label();
            if (to_do[run_idx].label.length() > 0)
                run_label += "_" + to_do[run_idx].label;
            nlohmann::json j_label = to_do[run_idx].j_label;

            if (test && run_alg == nullptr) {
                test_result = run_prob->test();
            } else {
                run_alg->set_label(run_label + "_run" + std::to_string(run));
                run_alg->set_seed(run);
                if (!run_alg->run(run_prob))
                    abort_program("Run " + std::to_string(run) + " (" + run_label + ") failed");
            }

            // Write results / messages under lock to avoid interleaving
            std::lock_guard lock(m);
            if (test && run_alg == nullptr) {
                std::cout << std::left;
                std::cout << std::setw(20) << run_prob->get_name()
                          << (test_result ? "PASSED" : "FAILED") << std::endl;
                if (!test_result)
                    error_occurred.store(true, std::memory_order_relaxed);
            } else {
                nlohmann::json j_result = run_alg->get_result();
                if (!j_label.is_null())
                    j_result.update(j_label);

                std::string j_result_str = j_result.dump();
                if (current_result > 0)
                    gzputs(gz_file_runs, ",\n");
                gzputs(gz_file_runs, j_result_str.c_str());
                const int rc = gzflush(gz_file_runs, Z_SYNC_FLUSH);
                if (rc != Z_OK)
                    throw std::runtime_error("Failed to flush gzipped output file");

                current_result++;
                std::cout << "Run " << run << " " << std::left << std::setw(45) << run_label << " "
                          << std::setw(12)
                          << std::to_string(std::chrono::duration<double>(
                                                std::chrono::steady_clock::now() - start_time)
                                                .count()) +
                                 " sec ";
                if (test) {
                    if (run_alg->get_target_reached())
                        std::cout << "PASSED";
                    else {
                        std::cout << "FAILED";
                        error_occurred.store(true, std::memory_order_relaxed);
                    }
                }
                std::cout << std::endl << std::flush;
            }
        }
    } catch (const std::exception &e) {
        abort_program(std::string("Error: ") + e.what());
    } catch (...) {
        abort_program("Unknown exception");
    }
}

void controller::do_runs() {
    // Without threads, no run would be performed and an empty result file would be written.
    if (num_threads == 0)
        throw std::invalid_argument("Parameter threads must be at least 1, got 0.");
#ifdef USE_MPI
    // Concurrent runs would mix their collective operations on MPI_COMM_WORLD.
    if (mpi_mode == "alg" && num_threads > 1)
        throw std::invalid_argument(
            "Concurrent runs are not supported with --mpi alg; "
            "use --threads 1 and --algThreads for parallelism within a run");
    for (const auto &a : alg_list) {
        if (mpi_mode == "alg" && num_nodes > 1)
            a->set_mpi(true);
        else
            a->set_mpi(false);
        a->set_num_nodes(num_nodes);
        a->set_node_rank(node_rank);
    }
#endif

    // CUDA constants are shared per process, and copying them fails while another run captures its
    // CUDA graph.
    bool uses_cuda = prob != nullptr && prob->get_evaluator() == "cuda";
#ifdef SSCE_CUDA_VERSION
    uses_cuda = uses_cuda || test; // Tests include the CUDA evaluator.
#endif
    if (num_threads > 1 && uses_cuda)
        throw std::invalid_argument(
            "Concurrent runs are not supported with the CUDA evaluator; "
            "use --threads 1 and --algThreads for parallelism within a run");

    if (num_runs > 0) {
        if (alg == nullptr)
            throw std::invalid_argument("Algorithm is required for performing runs");
        if (prob == nullptr)
            throw std::invalid_argument("Problem is required for performing runs");
        if (first_run == 0)
            throw std::invalid_argument("First run is 0");
        for (size_t i = first_run; i < first_run + num_runs; i++)
            to_do.emplace_back(problem::run_t{i, prob->clone(), alg->clone(), "", {}});
    } else if (benchmark) {
        if (alg == nullptr)
            throw std::invalid_argument("Algorithm is required for benchmarking");
        if (prob == nullptr)
            throw std::invalid_argument("Problem is required for benchmarking");
        prob->benchmark(alg, to_do);
    } else if (test) {
        for (auto &t : test_list)
            to_do.emplace_back(problem::run_t(1, std::move(std::get<0>(t)),
                                              std::move(std::get<1>(t)), std::move(std::get<2>(t)),
                                              {}));
    }
    // Without runs, the results of previous runs must not be overwritten.
    if (to_do.empty())
        return;

    next_idx = 0;
#ifdef USE_MPI
    mpi_dynamic_dispatch = (mpi_mode == "run" && num_nodes > 1);
    {
        std::lock_guard<std::mutex> lock(mpi_dispatch_mutex);
        mpi_dispatch_done = false;
        mpi_workers_done = false;
        mpi_idle_workers = 0;
        mpi_dispatch_error = nullptr;
        mpi_run_queue.clear();
    }
    mpi_next_idx = 0;
#endif

#ifdef USE_MPI
    if (mpi_dynamic_dispatch) {
        mpi_check(MPI_Win_create((node_rank == 0) ? &mpi_next_idx : nullptr,
                                 (node_rank == 0) ? sizeof(mpi_next_idx) : 0, sizeof(mpi_next_idx),
                                 MPI_INFO_NULL, MPI_COMM_WORLD, &win),
                  "MPI_Win_create");
        mpi_check(MPI_Win_set_errhandler(win, MPI_ERRORS_RETURN), "MPI_Win_set_errhandler");
        mpi_check(MPI_Win_lock_all(0, win), "MPI_Win_lock_all");
    }
#endif

    const std::string filename = get_file_label() + "_runs.json.gz";
    gz_file_runs = gzopen(filename.c_str(), "wt");
    if (gz_file_runs == nullptr)
        throw std::runtime_error("Cannot open output file: " + filename);
    gzputs(gz_file_runs, "[\n");

    current_result = 0;
    std::thread mpi_dispatch_thread;
#ifdef USE_MPI
    if (mpi_dynamic_dispatch)
        mpi_dispatch_thread = std::thread(&controller::mpi_dispatch_loop, this);
#endif

    std::vector<std::thread> thread;
    for (size_t i = 0; i < num_threads; i++)
        thread.emplace_back(&controller::thread, this);
    for (size_t i = 0; i < num_threads; i++)
        thread[i].join();

#ifdef USE_MPI
    {
        // Workers may have exited early (error); stop the dispatcher from waiting for them.
        std::lock_guard<std::mutex> lock(mpi_dispatch_mutex);
        mpi_workers_done = true;
    }
    mpi_refill_cv.notify_one();
    if (mpi_dispatch_thread.joinable())
        mpi_dispatch_thread.join();
    if (mpi_dynamic_dispatch) {
        mpi_check(MPI_Win_unlock_all(win), "MPI_Win_unlock_all");
        mpi_check(MPI_Win_free(&win), "MPI_Win_free");
    }
#endif

    const bool written = gzputs(gz_file_runs, "\n]\n") > 0;
    // Buffered data are written when the file is closed, so errors can occur only here. An exception
    // would abort other MPI nodes, which may still be writing their results.
    if (gzclose(gz_file_runs) != Z_OK || !written) {
        std::cerr << "> Error: Failed to write output file: " << filename << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
    }
}

int controller::run() {
    try {
        parse_options();
        if (parse_result.count("config"))
            read_config();
#ifdef USE_MPI
        // The configuration can set the MPI mode, so it is read first.
        init_mpi();
#endif
        if (parse_result.arguments().empty() || parse_result.count("help"))
            print_help();
        if (parse_result.count("info"))
            print_info();
        if (parse_result.count("version"))
            print_version();
        // Printing information without any runs must not write files.
        const bool print_only = parse_result.arguments().empty() || parse_result.count("help") ||
                                parse_result.count("info") || parse_result.count("version");
        if (print_only && num_runs == 0 && !benchmark && !test)
            return 0;
        check_launcher();
        // Only one of the modes would be performed and the others would be silently ignored.
        if ((num_runs > 0) + benchmark + test > 1)
            throw std::invalid_argument("Options --runs, --benchmark and --test cannot be combined");
        if (alg != nullptr && prob != nullptr)
            write_config();
        do_runs();
    } catch (const std::exception &e) {
        std::cerr << "> Error: " << e.what() << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
        abort_mpi();
    } catch (...) {
        std::cerr << "> Unknown exception" << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
        abort_mpi();
    }
    return error_occurred ? 1 : 0;
}

void controller::print_info() {
    interface::print_info();
    if (prob != nullptr)
        prob->print_info();
    if (alg != nullptr)
        alg->print_info();
}
} // namespace ssce::core
