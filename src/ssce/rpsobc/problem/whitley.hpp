/**
 * @file        whitley.hpp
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

#ifndef SSCE_RPSOBC_PROBLEM_WHITLEY_H
#define SSCE_RPSOBC_PROBLEM_WHITLEY_H

#include "ssce/core/algorithm.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {
/**
 * @brief Whitley function implementation.
 *
 * This class implements the Whitley function, a non-separable multimodal
 * benchmark problem for optimization algorithms:
 *
 * f(x) = sum_i sum_j (y_ij^2 / 4000 - cos(y_ij) + 1),
 * y_ij = 100 (x_i^2 - x_j)^2 + (1 - x_j)^2.
 *
 * The search space is [-10.24, 10.24]^D and the global optimum is f(1, ..., 1) = 0.
 * One evaluation takes O(D^2) operations.
 */
class whitley final : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    whitley() : problem("Whitley", "Whitley function") {}

    /**
     * @brief Copy constructor.
     */
    whitley(const whitley &s) : problem(s) {}

    /**
     * @brief Destructor.
     */
    ~whitley() override = default;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<whitley>(*this);
    }

    /**
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Benchmark the algorithm on this problem.
     * @param alg Algorithm instance to benchmark.
     * @param to_do Vector of runs to perform, where each run can contains a problem
     * instance and an algorithm instance.
     */
    void benchmark(std::shared_ptr<core::algorithm> alg, std::vector<run_t> &to_do) const override;

    /**
     * @brief Evaluate a single individual.
     * @param x Pointer to an array of length D (get_D()).
     * @return fitness value for the given individual.
     */
    double cpu_evaluate(const double x[]) const override;

    /**
     * @brief Test the evaluation implementation against known optimal configurations.
     * @return bool indicating whether the evaluation implementation passed the tests (true) or
     * failed (false).
     */
    bool test() const override;

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Launch async kernel evaluation on a CUDA stream.
     * @param d_x  Device pointer to input individuals (n * D doubles, row-major).
     * @param d_f  Device pointer to output fitness (n doubles).
     * @param n    Number of individuals.
     * @param stream CUDA stream to launch on (async, returns immediately).
     */
    void cuda_evaluate(const double *d_x, double *d_f, size_t n,
                       cudaStream_t stream) const override;
#endif

    void init() override; ///< initialize problem parameters
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_WHITLEY_H
