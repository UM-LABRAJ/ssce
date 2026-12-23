/**
 * @file        evaluator.cpp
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

#include "evaluator.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::core::rpsobc::evaluator {
/**
 * @brief Construct an evaluator with a reference to the problem instance and metadata.
 * @param prob Reference to the problem instance used for evaluation. It must already be
 * initialized with init().
 * @param name Name of the evaluator (e.g., "cpu", "cuda").
 * @param num_threads Number of threads to use for evaluation (0 = auto-detect).
 * @param MAX_Np Maximum population size (used to determine chunk size for parallel evaluation).
 */
evaluator::evaluator(problem &prob, std::string name, const size_t num_threads, const size_t MAX_Np)
    : prob_(prob), name_(std::move(name)), num_threads_(num_threads), MAX_Np_(MAX_Np),
      D_(prob.get_D()), chunk_(prob_.get_chunk()) {}
} // namespace ssce::core::rpsobc::evaluator