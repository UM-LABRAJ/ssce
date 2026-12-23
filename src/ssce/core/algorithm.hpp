/**
 * @file        algorithm.hpp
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

#ifndef SSCE_CORE_ALGORITHM_H
#define SSCE_CORE_ALGORITHM_H

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <zlib.h>

#include "barrier.hpp"
#include "interface.hpp"
#include "problem.hpp"

namespace ssce::core {
/**
 * @brief Base algorithm interface used by the controller.
 *
 * The class provides thread management, logging, NFEs/runtimes accounting
 * and basic partitioning helpers. Concrete algorithms must implement
 * `clone()`, `init()`, `main()` and `finalize()`.
 */
class algorithm : public interface {
  public:
    /**
     * @brief Construct algorithm with basic metadata.
     * @param name Friendly name used in posters and logs.
     * @param type_ Algorithm type (used to match problems and algorithms).
     * @param desc_ Human-readable description.
     */
    algorithm(const std::string &name, std::string type_, std::string desc_)
        : interface(name), type(std::move(type_)), desc(std::move(desc_)) {
        set_parameters();
    }

    /**
     * @brief Copy constructor.
     * @param a  Algorithm instance to copy from.
     */
    algorithm(const algorithm &a)
        : interface(a), type(a.type), desc(a.desc), label_(a.label_), nfes_lmt_(a.nfes_lmt_),
          runtime_lmt(a.runtime_lmt), num_threads(a.num_threads), log_level_(a.log_level_),
          bkt_(a.bkt_), sampling_nfes_(a.sampling_nfes_)
#ifdef USE_MPI
          ,
          num_nodes_(a.num_nodes_), node_rank_(a.node_rank_), mpi_(a.mpi_)
#endif
    {
        set_parameters();
    }

    /**
     * @brief Virtual destructor.
     */
    ~algorithm() override = default;

    /**
     * @brief Produce a polymorphic clone of this algorithm implementation.
     *
     * Implementations must return a std::unique_ptr to a new object of
     * the concrete derived type. The clone should copy enough of the
     * algorithm state to allow running independently from the original.
     *
     * @return std::unique_ptr<algorithm> newly allocated clone
     */
    virtual std::unique_ptr<algorithm> clone() const = 0;

    /** @brief Get algorithm type string used for matching problems. */
    std::string get_type() const { return type; }

    /** @brief Short human-readable description of the algorithm. */
    std::string get_desc() const { return desc; }

    /** @brief Return whether the optimization target was reached in last run. */
    bool get_target_reached() const { return target_reached; }

    /**
     * @brief Set textual label for this algorithm (appears in outputs).
     * @param label Label string.
     */
    void set_label(const std::string &label) { label_ = label; }

    /** @brief Get the label previously set via set_label(). */
    std::string get_label() const { return label_; }

    /** @brief Set RNG seed used by the worker threads. */
    void set_seed(const size_t seed) { seed_ = seed; }

    /**
     * @brief Get RNG seed used by the algorithm.
     *
     * In the distributed algorithm mode (--mpi alg) the seed is derived from the run seed and the
     * node rank, so nodes and runs use different random sequences.
     */
    size_t get_seed() const {
#ifdef USE_MPI
        if (is_mpi() && get_num_nodes() > 1) {
            std::seed_seq seq{seed_, get_node_rank()};
            std::uint32_t node_seed = 0;
            seq.generate(&node_seed, &node_seed + 1);
            return node_seed;
        }
#endif
        return seed_;
    }

    /** @brief Set maximum number of NFEs allowed for the run. */
    void set_nfes_lmt(const size_t nfes_lmt) { nfes_lmt_ = nfes_lmt; }

    /** @brief Set logging verbosity/level (0 = no logs). */
    void set_log_level(const size_t log_level) { log_level_ = log_level; }

    /** @brief Enable best-known-target handling for the algorithm. */
    void set_bkt(const bool bkt = true) { bkt_ = bkt; }

    /** @brief Set custom sampling NFEs thresholds. */
    void set_sampling_nfes(const std::vector<size_t> &sampling_nfes) {
        sampling_nfes_ = sampling_nfes;
    }

    /** @brief Set runtime limit in seconds. */
    void set_runtime_lmt(const unsigned int v) { runtime_lmt = v; }

    /**
     * @brief Register algorithm-specific command-line options into cxxopts.
     *
     * Subclasses call this to expose algorithm parameters on the CLI.
     * @param options cxxopts::Options object to extend
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Return MPI node rank (0 when MPI is not used).
     * @return node rank number
     */
    size_t get_node_rank() const {
#ifdef USE_MPI
        return node_rank_;
#else
        return 0;
#endif
    }

#ifdef USE_MPI
    /**
     * @brief Enable/disable MPI mode for the algorithm.
     * @param mpi true to enable MPI mode
     */
    void set_mpi(const bool mpi = true) { mpi_ = mpi; }

    /**
     * @brief Set number of MPI nodes available to this algorithm.
     * @param num_nodes number of nodes
     */
    void set_num_nodes(const size_t num_nodes) { num_nodes_ = num_nodes; }

    /**
     * @brief Set MPI node rank for this algorithm instance.
     * @param node_rank node rank number
     */
    void set_node_rank(const size_t node_rank) { node_rank_ = node_rank; }

    /**
     * @brief Check whether MPI mode is enabled for the algorithm.
     * @return true when MPI mode is enabled
     */
    bool is_mpi() const { return mpi_; }

    /**
     * @brief Get number of MPI nodes available to this algorithm.
     * @return number of nodes
     */
    size_t get_num_nodes() const { return num_nodes_; }

    /** @brief Set the MPI stop flag to signal termination across nodes (MPI mode). */
    void set_mpi_stop(const bool s = true) { mpi_stop = s; }

    /** @brief Check whether all MPI nodes have agreed to stop. */
    bool is_mpi_stop() const { return mpi_stop; }
#endif

    /**
     * @brief Run the algorithm using the provided problem instance.
     *
     * The problem is moved into the algorithm; the function creates worker
     * threads, seeds per-thread RNGs, starts a timeout watchdog and calls
     * the algorithm's internal workflow (init/main/finalize).
     *
     * @param run_prob unique_ptr to a problem instance (moved)
     * @return True if the run completed, false if it failed. The error is printed.
     */
    bool run(std::unique_ptr<problem> &run_prob);

  protected:
    /**
     * @brief Initialize algorithm and prepare for the run.
     *
     * Default implementation initializes timing, sets up barriers,
     * calls problem->init() and prepares logging structures. Derived
     * classes overriding init() should call the base implementation
     * (or repeat relevant setup) unless intentionally replacing it.
     */
    virtual void init();

    /**
     * @brief Synchronize all worker threads at a barrier point.
     */
    void barrier() const {
        if (!sync_point->arrive_and_wait())
            throw barrier_exception{};
    }

    /**
     * @brief Finalizes the algorithm run, compute final statistics and write logs.
     */
    virtual void finalize();

    /**
     * @brief Main worker function executed by each worker thread.
     *
     * Derived classes implement the core loop/work for each thread.
     * @param rng Reference to thread-local RNG.
     * @param tid Thread id (0..num_threads-1)
     */
    virtual void main(std::mt19937 &rng, size_t tid) = 0;

    /**
     * @brief Record current best solution statistics and optionally write a log.
     * @param num_logs Number of entries with the best solution to write into the log file.
     */
    void best_solution(size_t num_logs);

    /**
     * @brief Decide whether the algorithm should continue with next iteration.
     *
     * Default checks stop flags and synchronizes threads.
     * @return true if next iteration should proceed, false to stop.
     */
    virtual bool next_iteration();

    /** @brief Write a JSON log entry using registered log variables. */
    void write_log();

    /** @brief Get raw pointer to the problem currently bound to this algorithm. */
    problem *get_problem() const { return prob.get(); }

    /** @brief Return whether best-known-target mode is enabled. */
    bool is_bkt() const { return bkt_; }

    /** @brief Get problem dimensionality D (delegated to the problem). */
    size_t get_D() const { return D; }

    /** @brief Set whether the optimization target was reached in last run. */
    void set_target_reached(const bool tr = true) { target_reached = tr; }

    /** @brief Get number of threads configured for the algorithm. */
    size_t get_num_threads() const { return num_threads; }

    /** @brief Set number of worker threads to use for the algorithm. */
    void set_num_threads(const size_t threads) {
        num_threads = threads;
        sync_point->reset(num_threads);
    }

    /** @brief Get current logging level/verbosity. */
    size_t get_log_level() const { return log_level_; }

    /** @brief Check whether current NFEs is in the sampling NFEs list. */
    bool is_sample_nfes() const;

    /** @brief Get current number of function evaluations performed. */
    size_t get_nfes() const { return nfes; }

    /** @brief Increment current number of function evaluations by one. */
    void inc_nfes(const size_t v = 1) {
        nfes += v;
        if (nfes >= nfes_lmt_)
            stop.store(true);
    }

    /** @brief Get maximum number of function evaluations allowed. */
    size_t get_nfes_lmt() const { return nfes_lmt_; }

    /** @brief Get runtime limit in seconds. */
    unsigned int get_runtime_lmt() const { return runtime_lmt; }

    /** @brief Get elapsed runtime in seconds since the start of the run. */
    double get_runtime() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    }

    /** @brief Check whether the algorithm should stop (timeout or external). */
    bool should_stop() const { return stop; }

    /** @brief set the stop flag to signal the algorithm to terminate. */
    void set_stop(const bool s = true) { stop = s; }

    /** @brief Check whether sampling NFEs are configured for logging. */
    virtual bool sampling() const { return !sampling_nfes_.empty(); }

    /** @brief Check whether custom sampling NFEs are configured. */
    bool sampling_nfes() const { return !sampling_nfes_.empty(); }

  private:
    std::string type;   ///< Algorithm type identifier
    std::string desc;   ///< Human-readable description
    std::string label_; ///< Textual label for the algorithm instance
    size_t nfes{0};     ///< Current number of function evaluations
    size_t nfes_lmt_{std::numeric_limits<size_t>::max()}; ///< Maximum NFEs allowed
    size_t D{0};                                          ///< Problem dimensionality
    unsigned int runtime_lmt{
        std::numeric_limits<unsigned int>::max()}; ///< Runtime limit in seconds
    size_t b_nfes{0};                              ///< Best solution NFEs
    size_t num_threads{1};                         ///< Effective number of worker threads
    size_t seed_{0};                               ///< RNG seed
    size_t log_level_{0};                          ///< Logging verbosity level
    bool target_reached{false};                    ///< Whether target was reached
    std::atomic<bool> stop{false};                 ///< Stop flag (timeout or external)
    bool bkt_{false};                              ///< Best-known-target mode enabled
    double runtime{0.0};                           ///< Elapsed runtime
    double b_runtime{0.0};                         ///< Best solution runtime
    size_t speed{0};                               ///< Current speed (NFEs/second)
    std::unique_ptr<problem> prob{nullptr};        ///< Problem instance
    std::vector<size_t> sampling_nfes_{};          ///< NFEs values for sampling logs
    gzFile gz_file;                                ///< Gzipped log file stream
    std::chrono::time_point<std::chrono::steady_clock> start_time; ///< Run start time

    std::unique_ptr<core::barrier> sync_point; ///< Section sync barrier
    size_t first_log{true};                    ///< Current log entry index
    std::string prob_name;                     ///< Problem name
    std::exception_ptr worker_exception_{
        nullptr}; ///< First worker-thread exception propagated to run()
    std::atomic<bool> next_iteration_stop_{
        false}; ///< Iteration stop latch shared across worker threads
    mutable std::mutex worker_exception_mutex_; ///< Mutex to protect worker_exception_ access

#ifdef USE_MPI
    size_t num_nodes_{0};               ///< Number of MPI nodes
    size_t node_rank_{0};               ///< MPI node rank
    bool mpi_{false};                   ///< Whether MPI mode is enabled
    std::atomic<bool> mpi_stop = false; ///< MPI stop flag to signal termination across nodes
#endif

    /**
     * @brief Populate best-known target fitness value used by the algorithm.
     */
    virtual void set_bkt_fitness() = 0;

    /** @brief Register static result, log and info parameters. */
    void set_parameters();

    /*** @brief Thread main wrapper that handles exceptions. */
    void thread_main(std::mt19937 &rng, size_t tid);

    /** @brief Handle worker thread exceptions by setting the stop flag and storing the exception
     * pointer. */
    void break_barrier() const {
        if (sync_point)
            sync_point->break_barrier();
    }

    /** @brief Signal a worker thread failure by setting the stop flag and storing the exception
     * pointer. */
    void signal_worker_failure(const std::exception_ptr &e);
};
} // namespace ssce::core

#endif // SSCE_CORE_ALGORITHM_H
