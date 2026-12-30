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
 * as well as deciding together when to stop: when any node reaches the target fitness or when all
 * nodes finish. The synchronization is performed asynchronously to minimize idle time, and
 * the class provides methods to reset the state, tick the synchronization logic, and finalize the
 * communication at the end of the algorithm.
 */
class mpi {
  public:
    /**
     * @brief Reset the MPI synchronization state with the given parameters. This should be called
     * at the beginning of the algorithm run or when restarting it. It initializes the
     * synchronization period, problem dimension, number of nodes, and node rank.
     * @param sync_period The period (in seconds) between synchronization rounds. A value of 0 means
     * synchronization after every population evaluation.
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
            MPI_Wait(&pending_.req, MPI_STATUS_IGNORE);
        pending_.pending = false;
        pending_.req = MPI_REQUEST_NULL;
    }

    /**
     *  @brief Perform a synchronization tick to exchange the best solution and fitness across all
     * nodes, and check for stopping conditions. This should be called periodically (e.g., after
     * population evaluation) by the main thread of the algorithm to ensure that all nodes are aware
     * of the global best solution and can terminate promptly when the target fitness is reached or
     * other stopping conditions are met. The method checks if the synchronization period has
     * elapsed since the last synchronization, and if so, it completes any pending asynchronous
     * round, checks the stopping conditions using the current state of all nodes, and starts a new
     * asynchronous round to exchange the best solution across all nodes.
     * @tparam ApplyBest  //< Type of the callable used to apply the best solution and fitness
     * received from other nodes.
     * @tparam SetStop   //< Type of the callable used to set the stopping status based on the
     * global stopping conditions.
     * @param local_best_fitness  //< The best fitness value found locally on this node, used to
     * determine the best solution to share with other nodes.
     * @param local_best_solution //< The best solution vector found locally on this node, used to
     * share with other nodes if it has the best fitness.
     * @param target_reached //< Whether this node has reached the target fitness, which stops all
     * nodes.
     * @param finished //< Whether this node has finished (e.g., reached its evaluation or runtime
     * limit). Other nodes continue until they finish as well.
     * @param apply_best //< A callable that takes the best solution vector and fitness received
     * from other nodes and injects it to the local population (e.g., replacing the most similar
     * solution).
     * @param set_stop //< A callable that takes a boolean indicating whether the global stopping
     * condition has been met and sets the local stopping status accordingly.
     */
    template <typename ApplyBest, typename SetStop>
    void tick(const double local_best_fitness, const std::vector<double> &local_best_solution,
              const bool target_reached, const bool finished, ApplyBest &&apply_best,
              SetStop &&set_stop) {
        complete_if_ready(apply_best);

        if (MPI_Wtime() - last_sync_time_ < sync_period_)
            return;

        complete_pending(apply_best);
        set_stop(check_stop(target_reached, finished));
        start_async_round(local_best_fitness, local_best_solution);
        // Measured after the blocking operations, so waiting for a slow node does not count.
        last_sync_time_ = MPI_Wtime();
    }

    /**
     * @brief Wait until all nodes finish or any node reaches the target fitness. This should be
     * called by a node that has finished before the others. The node no longer evaluates solutions,
     * but it must take part in the synchronization rounds, because MPI collective operations
     * require all nodes. Solutions received while waiting are ignored.
     * @param local_best_fitness The best fitness value found locally on this node.
     * @param local_best_solution The best solution vector found locally on this node.
     * @param target_reached Whether this node has reached the target fitness.
     */
    void wait_for_all(const double local_best_fitness,
                      const std::vector<double> &local_best_solution, const bool target_reached) {
        bool stop = false;
        while (!stop) {
            finalize();
            // The same order of collective operations as in tick().
            stop = check_stop(target_reached, true);
            start_async_round(local_best_fitness, local_best_solution);
        }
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
        check(MPI_Wait(&pending_.req, MPI_STATUS_IGNORE), "MPI_Wait");
        pending_.pending = false;
        pending_.req = MPI_REQUEST_NULL;
    }

  private:
    /**
     *  @brief Internal structure to track the state of a pending asynchronous synchronization
     * round.
     */
    struct Pending {
        std::vector<double> solution;
        std::vector<double> fitness_by_rank;
        double best_fitness{std::numeric_limits<double>::max()};
        int root_rank{-1};
        MPI_Request req{MPI_REQUEST_NULL};
        bool pending{false};
    };

    double sync_period_{
        0.0}; //> Synchronization period in seconds. A value of 0 means synchronization after
              // every population evaluation.
    double last_sync_time_{0.0}; //> Timestamp of the last synchronization round, used to determine
                                 // when the next synchronization should occur.
    size_t dimension_{0}; //> Dimensionality of the problem being solved, used to size the solution
                          // vector for synchronization.
    size_t num_nodes_{0}; //> Total number of MPI nodes participating in the algorithm, used to size
                          // the fitness vector for synchronization.
    int node_rank_{0};    //> Rank of the current MPI node, used to identify the source of fitness
                          // values during synchronization.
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
     * it tests for their completion using MPI_Test. If the request has completed, it applies
     * the best solution using the provided callable and resets the pending state.
     * @tparam ApplyBest
     * @param apply_best
     */
    template <typename ApplyBest> void complete_if_ready(ApplyBest &&apply_best) {
        if (!pending_.pending)
            return;
        int done = 0;
        check(MPI_Test(&pending_.req, &done, MPI_STATUS_IGNORE), "MPI_Test");
        if (!done)
            return;
        pending_.pending = false;
        pending_.req = MPI_REQUEST_NULL;
        consume_completed_round(apply_best);
    }

    /**
     *  @brief Wait for the pending asynchronous synchronization round to complete, consume the
     * results, and apply the best solution. This should be called when the algorithm run is stopped
     * or restarted to ensure that any in-flight MPI requests are completed and the results are
     * processed. It checks if there are pending requests, and if so, it waits for them to complete
     * using MPI_Wait. After that, it applies the best solution using the provided callable and
     * resets the pending state.
     * @tparam ApplyBest
     * @param apply_best
     */
    template <typename ApplyBest> void complete_pending(ApplyBest &&apply_best) {
        if (!pending_.pending)
            return;
        check(MPI_Wait(&pending_.req, MPI_STATUS_IGNORE), "MPI_Wait");
        pending_.pending = false;
        pending_.req = MPI_REQUEST_NULL;
        consume_completed_round(apply_best);
    }

    /**
     * @brief Apply the best solution received in a completed synchronization round. This should be
     * called after confirming that the pending asynchronous round has completed (e.g., in
     * complete_if_ready() or complete_pending()).
     * @tparam ApplyBest The type of the callable used to apply the best solution and fitness
     * received from other nodes.
     * @param apply_best The callable that takes the best solution vector and fitness received from
     * other nodes and applies it to the local state (e.g., updating the best solution in the
     * population).
     */
    template <typename ApplyBest> void consume_completed_round(ApplyBest &&apply_best) {
        apply_best(pending_.solution, pending_.best_fitness);
    }

    /**
     * @brief Decide together with all other nodes whether to stop. The nodes stop if any node has
     * reached the target or if all nodes have finished. A single MPI_Allreduce sums both flags, so
     * all nodes receive the same values and make the same decision.
     * @param target_reached Whether this node has reached the target fitness.
     * @param finished Whether this node has finished (e.g., reached its evaluation or runtime
     * limit).
     * @return True if all nodes should stop.
     */
    bool check_stop(const bool target_reached, const bool finished) const {
        const int local[2] = {target_reached ? 1 : 0, finished ? 1 : 0};
        int global[2] = {0, 0};
        check(MPI_Allreduce(local, global, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD),
              "MPI_Allreduce(stop)");
        return global[0] > 0 || global[1] == static_cast<int>(num_nodes_);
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
     * nodes using MPI_Ibcast. Finally, it sets the pending state to indicate that there is an
     * ongoing synchronization round.
     * @param local_best_fitness The best fitness value found locally on this node, used to
     * determine the best solution to share with other nodes.
     * @param local_best_solution The best solution vector found locally on this node, used to share
     * with other nodes if it has the best fitness.
     */
    void start_async_round(const double local_best_fitness,
                           const std::vector<double> &local_best_solution) {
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
                         pending_.root_rank, MPI_COMM_WORLD, &pending_.req),
              "MPI_Ibcast(best_solution)");

        pending_.pending = true;
    }
};
} // namespace ssce::core::rpsobc

#endif // USE_MPI
#endif // SSCE_CORE_RPSOBC_MPI_HPP
