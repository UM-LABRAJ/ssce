/**
 * @file        rastrigin.hpp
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

#ifndef SSCE_RPSOBC_PROBLEM_RASTRIGIN_H
#define SSCE_RPSOBC_PROBLEM_RASTRIGIN_H

#include "ssce/core/algorithm.hpp"
#include "ssce/core/rpsobc/problem.hpp"

#ifdef SSCE_CUDA_VERSION
#include <cuda_runtime.h>
#endif

namespace ssce::rpsobc::problem {
/**
 * @brief Rastrigin function implementation.
 *
 * This class implements the Rastrigin function, a classic
 * benchmark problem for optimization algorithms.
 */
class rastrigin final : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    rastrigin() : problem("Rastrigin", "Rastrigin function") {}

    /**
     * @brief Copy constructor.
     */
    rastrigin(const rastrigin &r) : problem(r) {}

    /**
     * @brief Destructor.
     */
    ~rastrigin() override = default;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<rastrigin>(*this);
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
     * @brief Launch async CUDA kernel evaluation on a stream.
     */
    void cuda_evaluate(const double *d_x, double *d_f, size_t n,
                       cudaStream_t stream) const override;

#endif

    /**
     * @brief Register static info entries for the problem.
     */
    void init() override;
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_RASTRIGIN_H
