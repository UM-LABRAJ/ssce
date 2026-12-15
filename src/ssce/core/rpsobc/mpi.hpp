/**
 * @file        mpi.hpp
 * @author      Borko Bošković (borko.boskovic@um.si)
 * @copyright   (c) 2026
 */

#ifndef SSCE_CORE_RPSOBC_MPI_HPP
#define SSCE_CORE_RPSOBC_MPI_HPP

#ifdef USE_MPI

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mpi.h>

namespace ssce::core::rpsobc {
/**
 *  @brief Helper class to manage MPI-based synchronization and communication for the RPSOBC
 * algorithm. It handles periodic synchronization of the best solution and fitness across all nodes,
 * as well as checking for stopping conditions based on the global best fitness and number of
 * function evaluations. The synchronization is performed asynchronously to minimize idle time, and
 * the class provides methods to reset the state, tick the synchronization logic, and finalize the
 * communication at the end of the algorithm.
 */
class mpi {
  public:
    /**
     * @brief Reset the MPI synchronization state with the given parameters. This should be called
     * at the beginning of the algorithm run or when restarting it. It initializes the
     * synchronization period, problem dimension, number of nodes, and node rank, as well as
     * resetting the internal state for tracking the best fitness and number of function
     * evaluations.
     * @param sync_period The period (in seconds) between synchronization rounds. A value of 0 means
     * no synchronization.
     * @param dimension The dimensionality of the problem being solved, used to size the solution
     * vector.
     * @param num_nodes The total number of MPI nodes participating in the algorithm, used to size
     * the fitness vector.
     * @param node_rank The rank of the current MPI node, used to identify the source of fitness
     * values during synchronization.
     */
    void reset(const double sync_period, const size_t dimension, const size_t num_nodes,
               const size_t node_rank) {
        sync_period_ = sync_period;
        dimension_ = dimension;
        num_nodes_ = num_nodes;
        node_rank_ = static_cast<int>(node_rank);
        last_sync_time_ = MPI_Wtime();
        last_best_fitness_ = std::numeric_limits<double>::max();
        last_nfes_global_ = 0;
        have_exchange_state_ = false;
        pending_ = Pending{};
        pending_.solution.resize(dimension_);
        pending_.fitness_by_rank.resize(num_nodes_, std::numeric_limits<double>::max());
    }

    /**
     * @brief Discard any pending asynchronous synchronization rounds. This should be called when
     * the algorithm run is stopped or restarted to ensure that any in-flight MPI requests are
     * completed and the internal state is reset. It checks if there are pending requests, and if
     * so, it waits for them to complete if MPI is initialized and not finalized. After that, it
     * resets the pending state and request handles to indicate that there are no pending
     * synchronizations.
     */
    void discard_pending() noexcept {
        if (!pending_.pending)
            return;
        int initialized = 0;
        int finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (initialized && !finalized)
            MPI_Waitall(2, pending_.reqs, MPI_STATUSES_IGNORE);
        pending_.pending = false;
        pending_.reqs[0] = MPI_REQUEST_NULL;
        pending_.reqs[1] = MPI_REQUEST_NULL;
    }

    /**
     *  @brief Perform a synchronization tick to exchange the best solution and fitness across all
     * nodes, and check for stopping conditions. This should be called periodically (e.g., after
     * population evaluation) by the main thread of the algorithm to ensure that all nodes are aware
     * of the global best solution and can terminate promptly when the target fitness is reached or
     * other stopping conditions are met. The method checks if the synchronization period has
     * elapsed since the last synchronization, and if so, it completes any pending asynchronous
     * rounds, checks for stopping conditions based on the global best fitness and number of
     * function evaluations, and starts a new asynchronous round to exchange the local best solution
     * and fitness across all nodes.
     * @tparam ApplyBest  //< Type of the callable used to apply the best solution and fitness
     * received from other nodes.
     * @tparam SetStop   //< Type of the callable used to set the stopping status based on the
     * global stopping conditions.
     * @param local_best_fitness  //< The best fitness value found locally on this node, used to
     * determine the best solution to share with other nodes.
     * @param local_best_solution //< The best solution vector found locally on this node, used to
     * share with other nodes if it has the best fitness.
     * @param local_nfes  //< The number of function evaluations performed locally on this node,
     * used to compute the global number of evaluations during synchronization.
     * @param target_fitness  //< The target fitness value that, if reached by any node, should
     * trigger the stopping condition across all nodes.
     * @param nfes_limit  //< The limit on the number of function evaluations that, if reached
     * globally across all nodes, should trigger the stopping condition.
     * @param local_stop //< A boolean indicating whether the local stopping condition has been met
     * on this node, used to contribute to the global stopping condition.
     * @param apply_best //< A callable that takes the best solution vector and fitness received
     * from other nodes and injects it to the local population (e.g., replacing the most similar
     * solution).
     * @param set_stop //< A callable that takes a boolean indicating whether the global stopping
     * condition has been met and sets the local stopping status accordingly.
     */
    template <typename ApplyBest, typename SetStop>
    void tick(const double local_best_fitness, const std::vector<double> &local_best_solution,
              const uint64_t local_nfes, const double target_fitness, const uint64_t nfes_limit,
              const bool local_stop, ApplyBest &&apply_best, SetStop &&set_stop) {
        complete_if_ready(apply_best);

        const double now = MPI_Wtime();
        if (now - last_sync_time_ < sync_period_)
            return;
        last_sync_time_ = now;

        complete_pending(apply_best);
        check_stop(target_fitness, nfes_limit, local_stop, set_stop);
        start_async_round(local_best_fitness, local_best_solution, local_nfes);
    }

    /**
     *  @brief Finalize the MPI synchronization by ensuring that any pending asynchronous rounds are
     * completed. This should be called at the end of the algorithm run to ensure that all MPI
     * communication is completed and the internal state is reset. It checks if there are pending
     * requests, and if so, it waits for them to complete. After that, it resets the pending state
     * and request handles to indicate that there are no pending synchronizations.
     */
    void finalize() {
        if (!pending_.pending)
            return;
        check(MPI_Waitall(2, pending_.reqs, MPI_STATUSES_IGNORE), "MPI_Waitall");
        pending_.pending = false;
        pending_.reqs[0] = MPI_REQUEST_NULL;
        pending_.reqs[1] = MPI_REQUEST_NULL;
    }

  private:
    /**
     *  @brief Internal structure to track the state of a pending asynchronous synchronization
     * round.
     */
    struct Pending {
        std::vector<double> solution;
        std::vector<double> fitness_by_rank;
        uint64_t nfes_local{0};
        uint64_t nfes_global{0};
        double best_fitness{std::numeric_limits<double>::max()};
        int root_rank{-1};
        MPI_Request reqs[2] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL};
        bool pending{false};
    };

    double sync_period_{
        0.0}; //> Synchronization period in seconds. A value of 0 means no synchronization.
    double last_sync_time_{0.0}; //> Timestamp of the last synchronization round, used to determine
                                 // when the next synchronization should occur.
    size_t dimension_{0}; //> Dimensionality of the problem being solved, used to size the solution
                          // vector for synchronization.
    size_t num_nodes_{0}; //> Total number of MPI nodes participating in the algorithm, used to size
                          // the fitness vector for synchronization.
    int node_rank_{0};    //> Rank of the current MPI node, used to identify the source of fitness
                          // values during synchronization.
    double last_best_fitness_{
        std::numeric_limits<double>::max()}; //> The best fitness value received from other nodes
                                             // during the last synchronization round, used to check
                                             // for stopping conditions.
    uint64_t last_nfes_global_{
        0}; //> The global number of function evaluations computed during the last synchronization
            // round, used to check for stopping conditions.
    bool have_exchange_state_{false}; //> Flag indicating whether the state from the last
                                      // synchronization round (best fitness and global nfes) is
                                      // available and can be used for checking stopping conditions.
    Pending pending_{}; //> State of the currently pending asynchronous synchronization round for
                        // broadcasting, MPI request handles, and pending status.

    /**
     * @brief Check the return code of an MPI function call and throw a runtime error if it
     * indicates a failure. This is a helper function to simplify error handling for MPI calls
     * throughout the class. It takes the return code from an MPI function and a description of the
     * operation being performed, and if the return code is not MPI_SUCCESS, it throws a runtime
     * error with a message indicating which operation failed.
     * @param rc
     * @param what
     */
    static void check(const int rc, const char *what) {
        if (rc == MPI_SUCCESS)
            return;
        throw std::runtime_error(std::string(what) + " failed");
    }

    /**
     * @brief Check if the pending asynchronous synchronization round has completed and, if so,
     * consume the results and apply the best solution. This should be called periodically (e.g., at
     * the beginning of tick()) to ensure that the results from the previous synchronization round
     * are processed as soon as they are ready. It checks if there are pending requests, and if so,
     * it tests for their completion using MPI_Testall. If the requests have completed, it updates
     * the internal state with the best fitness and global number of evaluations received from other
     * nodes, applies the best solution using the provided callable, and resets the pending state.
     * @tparam ApplyBest
     * @param apply_best
     */
    template <typename ApplyBest> void complete_if_ready(ApplyBest &&apply_best) {
        if (!pending_.pending)
            return;
        int done = 0;
        check(MPI_Testall(2, pending_.reqs, &done, MPI_STATUSES_IGNORE), "MPI_Testall");
        if (!done)
            return;
        pending_.pending = false;
        pending_.reqs[0] = MPI_REQUEST_NULL;
        pending_.reqs[1] = MPI_REQUEST_NULL;
        consume_completed_round(apply_best);
    }

    /**
     *  @brief Wait for the pending asynchronous synchronization round to complete, consume the
     * results, and apply the best solution. This should be called when the algorithm run is stopped
     * or restarted to ensure that any in-flight MPI requests are completed and the results are
     * processed. It checks if there are pending requests, and if so, it waits for them to complete
     * using MPI_Waitall. After that, it updates the internal state with the best fitness and global
     * number of evaluations received from other nodes, applies the best solution using the provided
     * callable, and resets the pending state.
     * @tparam ApplyBest
     * @param apply_best
     */
    template <typename ApplyBest> void complete_pending(ApplyBest &&apply_best) {
        if (!pending_.pending)
            return;
        check(MPI_Waitall(2, pending_.reqs, MPI_STATUSES_IGNORE), "MPI_Waitall");
        pending_.pending = false;
        pending_.reqs[0] = MPI_REQUEST_NULL;
        pending_.reqs[1] = MPI_REQUEST_NULL;
        consume_completed_round(apply_best);
    }

    /**
     * @brief Consume the results from a completed synchronization round and apply the best
     * solution. This should be called after confirming that the pending asynchronous round has
     * completed (e.g., in complete_if_ready() or complete_pending()) to update the internal state
     * with the results received from other nodes and apply the best solution to the local state. It
     * updates the last best fitness and global number of evaluations with the values received from
     * the synchronization round, sets the flag indicating that the exchange state is available, and
     * calls the provided callable to apply the best solution and fitness received from other nodes
     * to the local state (e.g., updating the best solution in the population).
     * @tparam ApplyBest The type of the callable used to apply the best solution and fitness
     * received from other nodes.
     * @param apply_best The callable that takes the best solution vector and fitness received from
     * other nodes and applies it to the local state (e.g., updating the best solution in the
     * population).
     */
    template <typename ApplyBest> void consume_completed_round(ApplyBest &&apply_best) {
        last_best_fitness_ = pending_.best_fitness;
        last_nfes_global_ = pending_.nfes_global;
        have_exchange_state_ = true;
        apply_best(pending_.solution, pending_.best_fitness);
    }

    /**
     *  @brief Check the stopping conditions based on the global best fitness and number of function
     * evaluations received from other nodes during the last synchronization round, as well as the
     * local stopping condition. This should be called after confirming that the results from the
     * last synchronization round are available (e.g., in complete_if_ready() or complete_pending())
     * to determine if the algorithm should stop based on the global state. It checks if the best
     * fitness received from other nodes is better than or equal to the target fitness, or if the
     * global number of function evaluations is greater than or equal to the specified limit. If
     * either of these conditions is met, it sets the local stopping flag. It then performs an
     *  MPI_Allreduce to combine the local stopping flags from all nodes and determine if any node
     * has met the stopping condition, and sets the global stopping status accordingly using the
     * provided callable.
     * @tparam SetStop The type of the callable used to set the stopping status based on the global
     * stopping conditions.
     * @param target_fitness The target fitness value that, if reached by any node, should trigger
     * the stopping condition across all nodes.
     * @param nfes_limit The limit on the number of function evaluations that, if reached globally
     * across all nodes, should trigger the stopping condition.
     * @param local_stop A boolean indicating whether the local stopping condition has been met on
     * this node, used to contribute to the global stopping condition.
     * @param set_stop A callable that takes a boolean indicating whether the global stopping
     * condition has been met and sets the local stopping status accordingly.
     */
    template <typename SetStop>
    void check_stop(const double target_fitness, const uint64_t nfes_limit, const bool local_stop,
                    SetStop &&set_stop) const {
        int local = local_stop ? 1 : 0;
        if (have_exchange_state_ &&
            (last_best_fitness_ <= target_fitness || last_nfes_global_ >= nfes_limit))
            local = 1;

        int global = 0;
        check(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
              "MPI_Allreduce(stop)");
        set_stop(global != 0);
    }

    /**
     *  @brief Start a new asynchronous synchronization round to exchange the local best solution
     * and fitness across all nodes. This should be called after confirming that any previous
     * synchronization round has completed (e.g., in complete_if_ready() or complete_pending()) and
     * after checking the stopping conditions to initiate a new round of communication. It performs
     * an MPI_Allgather to collect the local best fitness values from all nodes, determines the
     * global best fitness and the rank of the node that has the best fitness, and if the current
     * node has the best fitness, it prepares the local best solution for broadcasting. It then
     *  initiates an asynchronous broadcast of the best solution from the root node to all other
     * nodes using MPI_Ibcast, and initiates an asynchronous all-reduce to compute the global number
     * of function evaluations using MPI_Iallreduce. Finally, it sets the pending state to indicate
     * that there is an ongoing synchronization round.
     * @param local_best_fitness The best fitness value found locally on this node, used to
     * determine the best solution to share with other nodes.
     * @param local_best_solution The best solution vector found locally on this node, used to share
     * with other nodes if it has the best fitness.
     * @param local_nfes The number of function evaluations performed locally on this node, used to
     * compute the global number of evaluations during synchronization.
     */
    void start_async_round(const double local_best_fitness,
                           const std::vector<double> &local_best_solution,
                           const uint64_t local_nfes) {
        if (local_best_solution.size() != dimension_)
            throw std::runtime_error("MPI exchange: local best solution size mismatch");

        check(MPI_Allgather(&local_best_fitness, 1, MPI_DOUBLE, pending_.fitness_by_rank.data(), 1,
                            MPI_DOUBLE, MPI_COMM_WORLD),
              "MPI_Allgather(best_fitness)");

        const auto best_it =
            std::min_element(pending_.fitness_by_rank.begin(), pending_.fitness_by_rank.end());
        pending_.root_rank =
            static_cast<int>(std::distance(pending_.fitness_by_rank.begin(), best_it));
        pending_.best_fitness = *best_it;

        if (node_rank_ == pending_.root_rank)
            std::copy(local_best_solution.begin(), local_best_solution.end(),
                      pending_.solution.begin());

        check(MPI_Ibcast(pending_.solution.data(), static_cast<int>(dimension_), MPI_DOUBLE,
                         pending_.root_rank, MPI_COMM_WORLD, &pending_.reqs[0]),
              "MPI_Ibcast(best_solution)");

        pending_.nfes_local = local_nfes;
        check(MPI_Iallreduce(&pending_.nfes_local, &pending_.nfes_global, 1, MPI_UINT64_T, MPI_SUM,
                             MPI_COMM_WORLD, &pending_.reqs[1]),
              "MPI_Iallreduce(nfes)");

        pending_.pending = true;
    }
};
} // namespace ssce::core::rpsobc

#endif // USE_MPI
#endif // SSCE_CORE_RPSOBC_MPI_HPP
