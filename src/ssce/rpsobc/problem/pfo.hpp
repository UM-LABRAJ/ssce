/**
 * @file        pfo.hpp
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

#ifndef SSCE_RPSOBC_PROBLEM_PFO_H
#define SSCE_RPSOBC_PROBLEM_PFO_H

#include "ssce/core/algorithm.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {
/**
 * @brief Protein folding optimization problem implementation.
 *
 * This class implements the Protein Folding Optimization (PFO) problem,
 * a complex optimization challenge based on predicting the 3D structure
 * of proteins from their amino acid sequences.
 */
class pfo final : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    pfo() : problem("PFO", "Protein folding optimization"), sequence_("1CB3") {}

    /**
     * @brief Copy constructor.
     */
    pfo(const pfo &p) : problem(p), sequence_(p.sequence_) {}

    /**
     * @brief Destructor.
     */
    ~pfo() override = default;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<pfo>(*this);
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
     * @param sol Pointer to an array of length D (get_D()).
     * @return fitness value for the given individual.
     */
    double cpu_evaluate(const double sol[]) const override;

    /**
     * @brief Set the protein label to be used in the optimization.
     * @param sequence Protein sequence string.
     */
    void set_sequence(const std::string &sequence) { this->sequence_ = sequence; }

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

    static constexpr size_t max_pfo_length = 128;
    ///< Maximum protein length supported by GPU PFO evaluators (due to fixed-size arrays in CUDA
    // kernels)

  private:
    /**
     * @brief Point structure representing 3D coordinates.
     */
    struct point {
        double x, y, z; ///< 3D coordinates of the point
    };

    std::string sequence_; ///< Protein sequence identifier
    std::string primary;   ///< Primary structure of the protein

    void init() override; ///< Initialize problem parameters before the run

#ifdef SSCE_CUDA_VERSION
    void cuda_init(const size_t device_id) override; ///< CUDA initialization
#endif
    /**
     * @brief Static database of known protein sequences and their best-known fitness.
     */
    struct protein {
        std::string sequence;
        std::string primary;
        double bk_fitness;
        std::vector<double> solution;
    };

    const static std::vector<protein> instance; ///< Protein instances database
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_PFO_H
