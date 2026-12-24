/**
 * @file        cuda.hpp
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

#ifndef SSCE_CORE_RPSOBC_EVALUATOR_CUDA_HPP
#define SSCE_CORE_RPSOBC_EVALUATOR_CUDA_HPP

#ifdef SSCE_CUDA_VERSION

#include "evaluator.hpp"
#include "ssce/core/problem.hpp"
#include <cuda_runtime.h>
#include <vector>

namespace ssce::core::rpsobc::evaluator {
/**
 * @brief CUDA-based evaluator implementation that evaluates solutions in parallel on one or more
 * CUDA-capable GPUs.
 */
class cuda final : public evaluator {
  public:
    /**
     * @brief Construct CUDA evaluator.
     * @param prob Reference to the problem instance used for evaluation. The problem must implement
     * the cuda_evaluate method.
     * @param num_threads Number of threads to use for evaluation (0 = auto-detect). Each thread
     * will have its own set of CUDA streams and buffers.
     * @param MAX_Np Maximum population size (used to determine chunk size for parallel evaluation).
     * This should be set to the maximum population size that will be evaluated to ensure that the
     * internal buffers are large enough.
     * @param devices List of CUDA device IDs to use for evaluation. If empty, all available devices
     * will be used. Each thread will be assigned to a device in a round-robin fashion based on its
     * thread ID.
     */
    explicit cuda(problem &prob, size_t num_threads, size_t MAX_Np,
                  const std::vector<size_t> &devices);

    /**
     * @brief Destructor that cleans up CUDA resources.
     */
    ~cuda() override;

    /**
     * @brief Configure the evaluator by setting up CUDA devices and determining the chunk size for
     * evaluation.
     */
    void configure();

    /**
     * @brief Asynchronously evaluate a range of solutions in the population on the assigned CUDA
     * device. This function copies the solutions to the GPU, launches the evaluation kernel, and
     * returns immediately. The caller must call wait_for_evaluation() to ensure that the results
     * are ready before accessing the fitness values.
     * @param pop Reference to the population containing the solutions to evaluate. The fitness
     * values will be written back to the population after evaluation.
     * @param from Starting index of the range of solutions to evaluate (inclusive).
     * @param to Ending index of the range of solutions to evaluate (exclusive).
     * @param tid Thread ID used to determine which CUDA device and stream to use for evaluation.
     * Each thread should call this function with its own thread ID to ensure that evaluations are
     * properly parallelized across devices and streams.
     */
    void async_evaluate(population &pop, size_t from, size_t to, size_t tid) override;

    /**
     * @brief Wait for all asynchronous evaluations launched by the specified thread ID to complete.
     * This function should be called after async_evaluate() to ensure that the fitness values are
     * ready before accessing them. This function synchronizes the CUDA streams associated with the
     * thread ID and copies the results back to the population.
     * @param tid Thread ID for which to wait for evaluation completion. This should match the
     * thread ID used in async_evaluate() calls.
     */
    void wait_for_evaluation(size_t tid) override;

    /**
     * @brief Count the number of available CUDA devices on the system.
     * @return Number of CUDA-capable devices detected. If there is an error querying the devices,
     * this function returns 0.
     */
    static size_t count_devices();

    /**
     * @brief Select the CUDA device for the specified thread ID. This function sets the current
     * CUDA device based on the thread ID and the list of devices provided during construction. Each
     * thread should call this function before launching any CUDA operations to ensure that it is
     * using the correct device.
     * @param tid
     */
    void select_device(size_t tid) const override;

  private:
    /**
     * @brief Internal structure to hold CUDA graph and executable for a specific evaluation slot.
     * Each slot corresponds to a specific thread and a specific chunk size. The graph captures the
     * sequence of CUDA operations for evaluating a chunk of solutions, and the exec is the
     * instantiated executable that can be launched multiple times with different input data.
     */
    struct GraphExec {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
    };

    /**
     * @brief Internal structure to hold all CUDA resources for a specific evaluation slot. Each
     * slot corresponds to a specific thread and a specific chunk size. The slot holds host and
     * device buffers for input and output, a CUDA stream for asynchronous execution, a CUDA event
     * for synchronization, and an optional CUDA graph executable for repeated evaluations with the
     * same chunk size.
     */
    struct Slot {
        size_t ck = 0;
        double *h_in = nullptr;
        double *h_out = nullptr;
        double *fit_dst = nullptr;
        double *d_in = nullptr;
        double *d_out = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        std::unique_ptr<GraphExec> graph = nullptr;
    };

    std::vector<size_t> devices_; //< List of CUDA device IDs to use for evaluation.
    std::vector<std::vector<Slot>>
        slots_; //< 2D vector of CUDA slots, indexed by thread ID and slot index.
    /**
     * @brief Current slot index for each thread ID, used to track which slot is currently in use
     * for asynchronous evaluation.
     */
    std::vector<size_t> current_slot;
    /**
     * @brief GPU mode for evaluation, determines how solutions are evaluated (warp/thread/block).
     */
    core::problem::gpu_mode_t mode_ = core::problem::gpu_mode_t::block;

    /**
     * @brief Add a new CUDA slot for the specified thread ID and chunk size. This function
     * allocates the necessary CUDA resources (host and device buffers, stream, event) for the slot
     * and adds it to the list of slots for the thread ID. The chunk size determines how many
     * solutions can be evaluated in this slot at once.
     * @param tid Thread ID for which to add the slot.
     * @param ck Chunk size for the slot, determines how many solutions can be evaluated in this
     * slot at once.
     */
    void add_slot(size_t tid, size_t ck);

    /**
     * @brief Free the CUDA resources associated with a slot.
     * @param s Reference to the slot whose resources should be freed.
     */
    static void free_slot(Slot &s) noexcept;

    /**
     *  @brief Free all CUDA resources associated with all slots for all thread IDs. This function
     * should be called during destruction to ensure that all CUDA resources are properly released.
     * This function synchronizes any active CUDA streams before freeing the resources to ensure
     * that all operations have completed. Errors are ignored, so it can be called from the
     * destructor.
     */
    void free_slots() noexcept;
};
} // namespace ssce::core::rpsobc::evaluator

#endif // SSCE_CUDA_VERSION
#endif // SSCE_CORE_RPSOBC_EVALUATOR_CUDA_HPP
