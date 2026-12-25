/**
 * @file        controller.hpp
 * @author      Borko Bošković (borko.boskovic@um.si)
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
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef SSCE_CORE_CONTROLLER_H
#define SSCE_CORE_CONTROLLER_H

#include <cxxopts.hpp>
#include <cstdint>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <zlib.h>

#include "algorithm.hpp"
#include "interface.hpp"
#include "problem.hpp"

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace ssce::core {

/**
 * @brief Controller class managing algorithms, problems and execution.
 *
 * The controller is responsible for parsing command-line options,
 * managing available algorithms and problems, coordinating runs,
 * and handling configuration files.
 */
class controller : public interface {
  public:
    /**
     * @brief Construct a controller with command-line arguments.
     * @param argc Argument count.
     * @param argv Argument vector.
     */
    explicit controller(int argc, char *argv[]);

    /**
     * @brief Destructor.
     */
    ~controller() override;

    /** Disable copy and move semantics */
    controller(const controller &) = delete;

    /** Disable copy and move semantics */
    controller &operator=(const controller &) = delete;

    /** Disable copy and move semantics */
    controller(controller &&) = delete;

    /** Disable copy and move semantics */
    controller &operator=(controller &&) = delete;

    /**
     * @brief Run the controller with the configured settings.
     * @return Exit code (0 for success, non-zero for errors).
     */
    [[nodiscard]] int run();

    /**
     * @brief Register an algorithm instance of type Algorithm.
     *
     * The algorithm is constructed with the forwarded arguments and
     * stored in the internal algorithm list. The controller remembers
     * the first algorithm's type to set a default opt_type.
     *
     * @tparam Algorithm Algorithm class deriving from ssce::core::algorithm
     * @tparam Args Constructor argument types
     * @param args Constructor arguments forwarded to Algorithm
     */
    template <typename Algorithm, typename... Args> void add_algorithm(Args &&...args) {
        static_assert(std::is_base_of_v<algorithm, Algorithm>,
                      "Algorithm must derive from ssce::core::algorithm");
        alg_list.emplace_back(std::make_shared<Algorithm>(std::forward<Args>(args)...));
        if (alg_list.size() == 1)
            opt_type = alg_list.back()->get_type();
    }

    /**
     * @brief Register a test case with specific problem and algorithm instances.
     * @param p Problem instance to use for the test (copied internally).
     * @param a Algorithm instance to use for the test (copied internally).
     * @param name Human-readable name for the test case (used in outputs).
     */
    void add_test(const problem &p, const algorithm &a, const std::string &name) {
        test_list.emplace_back(std::unique_ptr(p.clone()), std::unique_ptr(a.clone()), name);
    }

    /**
     * @brief Register a problem instance of type Problem.
     *
     * The problem is constructed with the forwarded arguments and stored
     * in the internal problem list. Its test case uses a clone, because the
     * arguments can be forwarded only once.
     *
     * @tparam Problem Problem class deriving from ssce::core::problem
     * @tparam Args Constructor argument types
     * @param args Constructor arguments forwarded to Problem
     */
    template <typename Problem, typename... Args> void add_problem(Args &&...args) {
        static_assert(std::is_base_of_v<problem, Problem>,
                      "Problem must derive from ssce::core::problem");
        auto p = std::make_shared<Problem>(std::forward<Args>(args)...);
        prob_list.push_back(p);
        test_list.emplace_back(p->clone(), nullptr, "Test " + p->get_name());
    }

    /**
     * @brief Register CLI options with cxxopts.
     *
     * This method adds controller-specific options to the provided
     * cxxopts::Options object.
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Print information about the controller, available algorithms
     * and problems.
     */
    void print_info() override;

    /** @brief Get the list of registered algorithms. */
    [[nodiscard]] const std::vector<std::shared_ptr<algorithm>> &get_algorithm_list() const {
        return alg_list;
    }

  private:
    int argc;    ///> Argument count
    char **argv; ///> Argument vector

    /**
     * @brief Configuration JSON object loaded from file or command-line.
     */
    nlohmann::json cfg;

    /**
     * @brief Currently selected algorithm and problem instances (single-run)
     */
    std::shared_ptr<algorithm> alg;
    std::shared_ptr<problem> prob;

    /**
     * @brief Registered algorithms and problems available to choose from.
     */
    std::vector<std::shared_ptr<algorithm>> alg_list;
    std::vector<std::shared_ptr<problem>> prob_list;
    std::vector<std::tuple<std::unique_ptr<problem>, std::unique_ptr<algorithm>, std::string>>
        test_list;

    std::string alg_name;  ///< Selected algorithm name (from CLI/config)
    std::string prob_name; ///< Selected problem name (from CLI/config)
    std::string opt_type;  ///< Optimization type (set from first algorithm)
    std::string cfg_file;  ///< Path to configuration file
    std::string label;     ///< Optional label for run outputs

    size_t num_runs{0};    ///< Number of runs to execute
    size_t num_threads{0}; ///< Number of worker threads to use
    size_t first_run{0};   ///< Index of first run
    size_t next_idx{0};    ///< Next run index

    int node_rank{0}; ///< MPI node rank (if MPI enabled)

    bool benchmark{false}; ///< Benchmark mode flag
    bool test{false};      ///< Test mode flag

    std::mutex m; ///< Mutex protecting shared state

    cxxopts::ParseResult parse_result; ///< Parsed command-line options
    cxxopts::Options cli_options;      ///< CLI options descriptor (renamed to avoid shadowing)

    std::vector<problem::run_t> to_do; ///< Scheduled runs
    gzFile gz_file_runs;               ///< Gzipped output file for runs (if zip enabled)
    size_t current_result{0};          ///< Index of current result

#ifdef SSCE_CUDA_VERSION
    int num_devices{0}; ///< Number of CUDA devices detected
#endif

#ifdef USE_MPI
    std::string mpi_mode; ///< MPI mode string
    int num_nodes{0};     ///< Number of MPI nodes
    std::uint64_t mpi_next_idx{0}; ///< Shared run index counter for MPI RMA scheduling
    MPI_Win win{};                ///< MPI window for shared scheduler counter

    bool mpi_dynamic_dispatch{false}; ///< Whether dynamic MPI run dispatch is active
    bool mpi_dispatch_done{false};    ///< Signals that dispatcher has no more indices
    size_t mpi_idle_workers{0};       ///< Workers currently waiting for a run index
    bool mpi_workers_done{false};     ///< Signals that all worker threads have exited
    std::exception_ptr mpi_dispatch_error; ///< Dispatcher thread error propagated to workers
    std::deque<size_t> mpi_run_queue;      ///< Local queue of pending run indices
    std::mutex mpi_dispatch_mutex;         ///< Guards dispatcher queue/state
    std::condition_variable mpi_dispatch_cv; ///< Notifies workers about new indices/state
    std::condition_variable mpi_refill_cv;   ///< Notifies dispatcher that an index may be needed

    /**
     * @brief Initialize MPI environment if enabled.
     */
    void init_mpi();

    /**
     * @brief Background dispatcher that fetches chunks of run indices via MPI RMA.
     */
    void mpi_dispatch_loop();

    /**
     * @brief Pop one run index from local queue (or return false when exhausted).
     */
    bool mpi_take_run_index(size_t &run_idx);
#endif

    /**
     * @brief Add static info entries for controller.
     */
    void add_info();

    /**
     * @brief Parse CLI options and configuration file.
     */
    void parse_options();

    /**
     * @brief Print help message for CLI.
     */
    void print_help() const;

    /**
     * @brief Print library/executable version information.
     */
    static void print_version();

    /**
     * @brief Find and select problem implementation based on configuration.
     */
    void find_problem();

    /**
     * @brief Find and select algorithm implementation based on configuration.
     */
    void find_algorithm();

    /**
     * @brief Read configuration file specified in cfg_file into cfg.
     *
     * Throws std::runtime_error if the file cannot be read or parsed.
     */
    void read_config();

    /**
     * @brief Set the options of the selected algorithm or problem from its section of cfg. Without
     * the section, the default values are used.
     * @param section Name of the section ("algorithm" or "problem").
     * @param selected Name selected in the controller options.
     * @param component Selected algorithm or problem, nullptr if none is selected.
     * @throws std::invalid_argument if the name or the type in the section does not match.
     */
    void read_component_config(const std::string &section, const std::string &selected,
                               interface *component);

    /**
     * @brief Write current configuration to disk (used for reproducibility).
     */
    void write_config() const;

    /**
     * @brief Print the message and terminate the program immediately, including all MPI nodes. The
     * results of runs already completed by this node remain saved.
     * @param message Description of the failure.
     */
    [[noreturn]] void abort_program(const std::string &message);

    /**
     * @brief Terminate all MPI nodes if MPI is initialized. Without this, other nodes would wait
     * for the failed node forever. Has no effect in runs without MPI.
     */
    static void abort_mpi();

    /**
     * @brief Check that the program was not launched as several independent processes (e.g., with
     * mpirun, but without --mpi), because they would write to the same files.
     * @throws std::exception if several processes that do not cooperate are detected.
     */
    void check_launcher() const;

    /**
     * @brief Get the label used for output files. In MPI mode, it starts with the node rank, so
     * each node writes its own files.
     */
    std::string get_file_label() const;

    /**
     * @brief Execute the scheduled runs (main worker loop).
     */
    void do_runs();

    /**
     * @brief Worker thread entry point used when running with multiple threads.
     */
    void thread();
};
} // namespace ssce::core

#endif // SSCE_CORE_CONTROLLER_H
