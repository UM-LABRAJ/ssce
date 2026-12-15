/**
 * @file        cpu.hpp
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

#ifndef SSCE_CORE_RPSOBC_EVALUATOR_CPU_HPP
#define SSCE_CORE_RPSOBC_EVALUATOR_CPU_HPP

#include "evaluator.hpp"

namespace ssce::core::rpsobc::evaluator {

/**
 *  @brief CPU-based evaluator implementation that evaluates solutions sequentially.
 */
class cpu final : public evaluator {
  public:
    /**
     * @brief Construct CPU evaluator with a reference to the problem instance.
     * @param prob  Reference to the problem instance used for evaluation.
     * @param num_threads Number of threads to use for evaluation (0 = auto-detect).
     * @param MAX_Np Maximum population size (used to determine chunk size for parallel evaluation).
     */
    explicit cpu(problem &prob, const size_t num_threads, const size_t MAX_Np)
        : evaluator(prob, "cpu", num_threads, MAX_Np) {
        configure();
    }

    /**
     * @brief Configure the evaluator by setting the number of threads and chunk size based on the
     * maximum population size.
     */
    void configure();

    /**
     * @brief Synchronously evaluate a range of solutions in the population.
     * @param pop Reference to the population containing the solutions to evaluate.
     * @param from Starting index of the range of solutions to evaluate (inclusive).
     * @param to Ending index of the range of solutions to evaluate (exclusive).
     * @param tid Thread ID (ignored in this implementation since evaluation is synchronous).
     */
    void async_evaluate(population &pop, size_t from, size_t to, size_t tid) override;

    /**
     *  @brief It is a no-op since evaluations are synchronous.
     *  @param tid Thread ID (ignored in this implementation).
     */
    void wait_for_evaluation([[maybe_unused]] const size_t tid) override {}
};

} // namespace ssce::core::rpsobc::evaluator

#endif // SSCE_CORE_RPSOBC_EVALUATOR_CPU_HPP
