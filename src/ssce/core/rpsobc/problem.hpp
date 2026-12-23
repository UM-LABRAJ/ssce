/**
 * @file        problem.hpp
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

#ifndef SSCE_PROBLEM_H
#define SSCE_PROBLEM_H

#include <stdexcept>

#include "population.hpp"
#include "ssce/core/problem.hpp"

namespace ssce::core::rpsobc {

/**
 * @brief A class representing the optimization problem for the RPSO-BC algorithm.
 */
class problem : public core::problem {
  public:
    /**
     * @brief Construct a new problem instance.
     * @param name Human-readable name of the problem.
     * @param desc Short description of the problem.
     */
    problem(const std::string &name, const std::string &desc)
        : core::problem(name, "rpsobc", desc) {}

    /**
     * @brief Copy constructor.
     */
    problem(const problem &p)
        : core::problem(p), min_(p.min_), max_(p.max_), bkt_fitness_(p.bkt_fitness_),
          epsilon_(p.epsilon_) {}

    /**
     * @brief Destructor.
     */
    ~problem() override = default;

    /**
     * @brief Evaluate a single individual.
     * @param x Pointer to an array of length D (get_D()).
     * @return fitness value for the given individual.
     */
    virtual double cpu_evaluate(const double x[]) const = 0;

    /**
     * @brief Evaluate a sub-range of the population on CPU.
     * @param pop population to evaluate.
     * @param b range of indices to evaluate (start/end).
     */
    void cpu_evaluate(population &pop, bound_t b) const;

    /**
     * @brief Evaluate entire population on CPU.
     * @param pop population to evaluate.
     */
    void cpu_evaluate(population &pop) const { cpu_evaluate(pop, {0, pop.size()}); }

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Evaluate a batch of individuals on GPU. It must be overridden by CUDA-enabled
     * problems; the default implementation throws std::runtime_error.
     * @param d_x Pointer to device memory containing the input solutions (size: n * D).
     * @param d_f Pointer to device memory where the output fitness values should be written (size:
     * n).
     * @param n Number of individuals to evaluate (size of the batch).
     * @param stream  CUDA stream to use for the evaluation kernel.
     */
    virtual void cuda_evaluate([[maybe_unused]] const double *d_x, [[maybe_unused]] double *d_f,
                               [[maybe_unused]] size_t n,
                               [[maybe_unused]] cudaStream_t stream) const {
        throw std::runtime_error("Problem " + get_name() + " does not support the CUDA evaluator");
    }

    /**
     * @brief Flatten a 3D matrix (vector of vector of vectors) into a 1D vector in row-major order.
     * @param matrix 3D matrix to flatten.
     * @return  Flattened 1D vector containing all elements of the input matrix in row-major order.
     */
    static std::vector<double>
    flatten_3D_matrix(const std::vector<std::vector<std::vector<double>>> &matrix);

    /**
     * @brief Flatten a 2D matrix (vector of vectors) into a 1D vector in row-major order.
     * @param matrix 2D matrix to flatten.
     * @return  Flattened 1D vector containing all elements of the input matrix in row-major order.
     */
    static std::vector<double> flatten_2D_matrix(const std::vector<std::vector<double>> &matrix);

    /**
     * @brief Flatten a 2D matrix of size_t values into a 1D vector of uint in row-major order.
     * @param matrix 2D matrix to flatten.
     * @return  Flattened 1D vector of uint containing all elements of the input matrix in row-major
     * order.
     */
    static std::vector<uint> flatten_size_matrix(const std::vector<std::vector<size_t>> &matrix);

    /**
     * @brief Flatten a vector of vectors of doubles into a single 1D vector with padding. Each
     * inner vector is copied into the output vector with a stride, and any unused elements in the
     * stride are filled with zeros.
     * @param vectors Vector of vectors to flatten. Each inner vector can have a different size, but
     * must not exceed the stride.
     * @param stride  Stride for padding. Each inner vector will be copied into the output vector
     * with this stride, and any unused elements will be filled with zeros. The stride must be
     * greater than or equal to the maximum size of the inner vectors.
     * @return  Flattened 1D vector containing all elements of the input vectors with padding
     * according to the specified stride. The size of the output vector will be vectors.size() *
     * stride.
     */
    static std::vector<double>
    flatten_padded_vectors(const std::vector<std::vector<double>> &vectors, size_t stride);
#endif
    /**
     * @brief Get the best-known target fitness value.
     * @return the best-known target fitness.
     */
    [[nodiscard]] double get_bkt_fitness() const { return bkt_fitness_; }

    /**
     * @brief Get the epsilon value that represents available tolerance.
     * @return epsilon.
     */
    [[nodiscard]] double get_epsilon() const { return epsilon_; }

    /**
     * @brief Set the best-known target fitness value.
     * @param bkt_fitness new best-known target fitness.
     */
    void set_bkt_fitness(const double bkt_fitness) { bkt_fitness_ = bkt_fitness; }

    /**
     * @brief Get lower bounds vector (copy).
     * @return vector of lower bounds.
     */
    [[nodiscard]] std::vector<double> get_min() const { return min_; }

    /**
     * @brief Get upper bounds vector (copy).
     * @return vector of upper bounds.
     */
    [[nodiscard]] std::vector<double> get_max() const { return max_; }

    /**
     * @brief Set lower bounds.
     * @param min vector of lower bounds.
     */
    void set_min(const std::vector<double> &min) { min_ = min; }

    /**
     * @brief Set upper bounds.
     * @param max vector of upper bounds.
     */
    void set_max(const std::vector<double> &max) { max_ = max; }

    /**
     * @brief Set epsilon that represents available tolerance.
     * @param epsilon new epsilon value.
     */
    void set_epsilon(const double epsilon) { epsilon_ = epsilon; }

    /**
     * @brief Register CLI/configuration options.
     * @param options cxxopts options object.
     */
    void register_options(cxxopts::Options &options) override {
        core::problem::register_options(options);
        add_option(options, "epsilon", "Allowed error", epsilon_, "1e-08");
    }

  private:
    std::vector<double> min_;                                 ///> Lower bounds
    std::vector<double> max_;                                 ///> Upper bounds
    double bkt_fitness_ = std::numeric_limits<double>::max(); ///> Best-known target fitness
    double epsilon_ = 1e-8;                                   ///> Available tolerance
};
} // namespace ssce::core::rpsobc

#endif // SSCE_PROBLEM_H
