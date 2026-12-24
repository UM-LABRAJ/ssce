/**
 * @file        ljc.hpp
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

#ifndef SSCE_RPSOBC_PROBLEM_LJC_H
#define SSCE_RPSOBC_PROBLEM_LJC_H

#include "ssce/core/algorithm.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {
/**
 * @brief Lennard-Jones Clusters (LJC) problem implementation.
 *
 * This class implements the Lennard-Jones Clusters (LJC) problem,
 * a well-known benchmark in optimization based on finding the
 * minimum energy configuration of a cluster of atoms.
 */
class ljc final : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    ljc() : problem("LJC", "Lennard-Jones Clusters"), N_(3) {
        set_D(0);
        add_info();
    }

    /**
     * @brief Copy constructor.
     */
    ljc(const ljc &l) : problem(l), N_(l.N_) { add_info(); }

    /**
     * @brief Destructor.
     */
    ~ljc() override = default;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<ljc>(*this);
    }

    /**
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Benchmark the algorithm on this problem.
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

    /**
     * @brief Select the CUDA device and check that its shared memory is sufficient for the number
     * of atoms.
     * @param device_id CUDA device id.
     * @throws std::invalid_argument if the cluster is too large for the selected GPU mode.
     */
    void cuda_init(size_t device_id) override;
#endif

    /**
     * @brief Set the number of atoms in the cluster.
     * @param N number of atoms.
     */
    inline void set_N(const size_t N) { N_ = N; }

  private:
    size_t N_;                                                   ///< number of atoms in the cluster
    static const std::vector<std::vector<double>> bk_optima;     ///< known optimal configurations
    const static std::vector<std::pair<size_t, double>> targets; ///< known target fitness values

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Get the number of threads per block in the modes warp and block.
     */
    [[nodiscard]] size_t cuda_block_threads() const;
#endif

    void init() override; ///< Initialize problem before the run
    void add_info();      ///< Add static info entries for description and type

    /**
     * @brief Compute the number of variables (D) based on the number of atoms (N).
     * @param D the number of variables (dimension) for the problem, which is derived from the
     * number of atoms N.
     * @return  the number of atoms corresponding to the given dimension D, calculated as follows:
     *          - If D == 1, return 2 (special case for 2 atoms with 5 variables).
     *          - Otherwise, return (D + 6) / 3, which corresponds to the number of atoms for D
     * variables in the general case (D = 3N - 6).
     */
    [[nodiscard]] static size_t atom_count_from_D(const size_t D) {
        return D == 1 ? 2 : (D + 6) / 3;
    }

    /**
     * @brief Compute the number of GPU threads to use based on the number of variables (D).
     * @param D the number of variables (dimension) for the problem, which is derived from the
     * number of atoms N.
     * @return  the number of GPU threads to use for evaluation, calculated as the next power of two
     * greater than or equal to the number of atoms (derived from D), with a minimum of 64 threads.
     * This is computed as follows:
     *          - First, calculate the number of atoms from D using the atom_count_from_D function.
     *          - Then, determine the required number of threads as atoms - 1 (since the evaluation
     * involves pairwise interactions, we need threads for each atom except one).
     */
    [[nodiscard]] static size_t gpu_threads(const size_t D) {
        const size_t atoms = atom_count_from_D(D);
        size_t width = 1;
        const size_t required = atoms > 1 ? atoms - 1 : 1;
        while (width < required)
            width <<= 1;
        return width < 64 ? 64 : width;
    }
};

} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_LJC_H
