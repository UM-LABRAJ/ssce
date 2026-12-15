/**
 * @file        evaluator.hpp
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
 *
 * Decouples the evaluation backend (CPU, CUDA, ...) from the
 * algorithm logic. Each thread holds its own evaluator instance.
 *
 * Usage pattern:
 *   evaluator->async_evaluate(pop, from, to);   // async, repeatable with the same population
 *   evaluator->wait_for_evaluation();           // wait for all in-flight evaluations
 */

#ifndef SSCE_CORE_RPSOBC_EVALUATOR_EVALUATOR_HPP
#define SSCE_CORE_RPSOBC_EVALUATOR_EVALUATOR_HPP

#include "ssce/core/rpsobc/population.hpp"

namespace ssce::core::rpsobc {
class problem;
}

namespace ssce::core::rpsobc::evaluator {

/**
 *  @brief Abstract base class for evaluating the fitness of solutions in a population.
 */
class evaluator {
  public:
    /**
     *  @brief Construct an evaluator with a reference to the problem instance and metadata.
     *  @param prob  Reference to the problem instance used for evaluation.
     *  @param name  Name of the evaluator (e.g., "cpu", "cuda").
     *  @param num_threads Number of threads to use for evaluation (0 = auto-detect).
     *  @param MAX_Np Maximum population size (used to determine chunk size for parallel
     * evaluation).
     */
    evaluator(problem &prob, std::string name, size_t num_threads, size_t MAX_Np);

    /**
     * @brief Virtual destructor to allow proper cleanup in derived classes.
     */
    virtual ~evaluator() = default;

    /**
     * @brief Get the name of the evaluator (e.g., "cpu", "cuda").
     * @return Name of the evaluator.
     */
    [[nodiscard]] std::string get_name() const { return name_; }

    /**
     * @brief Asynchronously evaluation of individuals pop[from..to).
     * @param pop  Population containing individuals and fitness array.
     * @param from First individual index (inclusive).
     * @param to   Last individual index (exclusive).
     * @param tid  Thread ID.
     */
    virtual void async_evaluate(population &pop, size_t from, size_t to, size_t tid) = 0;

    /**
     * @brief Wait for evaluations launched by the specified thread ID to complete.
     * @param tid Thread ID for which to wait for evaluation completion.
     */
    virtual void wait_for_evaluation(size_t tid) = 0;

    /**
     * @brief Optional initialization method called once per thread before the first evaluation.
     * @param tid Thread ID.
     */
    virtual void init([[maybe_unused]] size_t tid) {}

    /**
     * @brief Get the number of threads configured for this evaluator.
     * @return  Number of threads used for evaluation.
     */
    [[nodiscard]] size_t get_num_threads() const { return num_threads_; }

    /**
     * @brief Get the chunk size used for parallel evaluation.
     * @return Chunk size (number of individuals evaluated in one batch).
     */
    [[nodiscard]] size_t get_chunk() const { return chunk_; }

    /**
     * @brief Select the device to use for evaluation.
     * @param tid Thread ID.
     */
    virtual void select_device([[maybe_unused]] size_t tid) const {};

  protected:
    problem &prob_;      ///< Reference to the problem instance used for evaluation.
    std::string name_;   ///< Name of the evaluator (e.g., "cpu", "cuda").
    size_t num_threads_; ///< Number of threads to use for evaluation (0 = auto-detect).
    size_t MAX_Np_;      ///< Maximum population size (used to determine chunk size for parallel
                         ///< evaluation).
    size_t D_;           ///< Dimensionality of the problem (number of parameters per solution).
    size_t chunk_; ///< Chunk size for parallel evaluation (number of individuals evaluated in one
                   ///< batch).
};

} // namespace ssce::core::rpsobc::evaluator

#endif // SSCE_CORE_RPSOBC_EVALUATOR_EVALUATOR_HPP
