/**
 * @file        cec19.hpp
 * @author      Original: Noor Awad; Reimplemented: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2018; Reimplemented: 2026 Borko Bošković
 *
 * @note        Based on code from "CEC" by Noor Awad
 *              Original source: https://github.com/P-N-Suganthan/CEC2019/tree/master
 *              Permission to reimplement and redistribute under GPL-3.0 has been explicitly
 *              granted by Prof. P.-N. Suganthan
 *
 * This file is part of Scalable Stochastic Computing Environment.
 *
 * Scalable Stochastic Computing Environment is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 3
 * as published by the Free Software Foundation.
 *
 * Scalable Stochastic Computing Environment is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef SSCE_RPSOBC_PROBLEM_CEC19_H
#define SSCE_RPSOBC_PROBLEM_CEC19_H

#include <numbers>

#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {

namespace cec19util {

/***
 * @brief Fast power function for compile-time calculations.
 * @param x Base value.
 * @param p Exponent (non-negative integer).
 * @return x raised to the power of p.
 */
constexpr static double fast_pow(const double x, const size_t p) {
    double res = 1;
    for (size_t i = 0; i != p; i++)
        res *= x;
    return res;
}

/**
 * @brief Precomputed data for the Weierstrass function.
 * @return 2D array containing precomputed values.
 */
constexpr std::array<std::array<double, 2>, 21> weierstrass_data() {
    std::array<std::array<double, 2>, 21> arr{};
    for (size_t j = 0; j <= 20; j++) {
        arr[j][0] = fast_pow(0.5, j);
        arr[j][1] = 2.0 * std::numbers::pi * fast_pow(3, j);
    }
    return arr;
}

} // namespace cec19util

/**
 * @brief CEC 2019 benchmark functions implementation.
 *
 * This class implements the CEC 2019 benchmark functions,
 * a widely used set of test problems for evaluating optimization algorithms.
 */
class cec19 final : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    cec19();

    /**
     * @brief Copy constructor.
     */
    cec19(const cec19 &cec);

    /**
     * @brief Destructor.
     */
    ~cec19() override {
#ifdef SSCE_CUDA_VERSION
        cuda_free(cuda_rotate);
#endif
    }

    /**
     * @brief Assignment is disabled, because device memory has a single owner.
     */
    cec19 &operator=(const cec19 &) = delete;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]]
    std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<cec19>(*this);
    }

    /**
     * @brief Benchmark the algorithm on this problem.
     * @param alg Algorithm instance to benchmark.
     * @param to_do Vector of runs to perform, where each run can contains a problem instance and
     * an algorithm instance.
     */
    void benchmark(std::shared_ptr<core::algorithm> alg, std::vector<run_t> &to_do) const override;

    /**
     * @brief Evaluate a single individual.
     * @param x Pointer to an array of length D (get_D()).
     * @return fitness value for the given individual.
     */
    double cpu_evaluate(const double x[]) const override;

    /**
     * @brief Register command-line options for the problem.
     * @param options Reference to cxxopts::Options object.
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Set the function index to evaluate.
     * @param f Function index.
     */
    void set_fun(const size_t f) { fun = f; }

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Evaluate a batch of individuals on GPU.
     * @param d_x Pointer to device memory containing the input solutions (size: n * D).
     * @param d_f Pointer to device memory where the output fitness values should be written (size:
     * n).
     * @param n Number of individuals to evaluate (size of the batch).
     * @param stream CUDA stream to use for the evaluation kernel.
     */
    void cuda_evaluate(const double *d_x, double *d_f, size_t n,
                       cudaStream_t stream) const override;
#endif

    [[nodiscard]] bool test() const
        override; /**< Test the evaluation implementation against known optimal configurations */

    [[nodiscard]] std::vector<std::vector<double>> get_oshift() const {
        return oshift;
    } /**< Get the shift vectors. */
    [[nodiscard]] std::vector<std::vector<std::vector<double>>> get_rotate_m() const {
        return rotate_m;
    } /**< Get the rotation matrices.*/

    void init() override; /***< problem initialization */

  private:
    size_t fun;                                                ///< function index
    std::string dir;                                           ///< directory of data files
    typedef double (cec19::*evaluate_t)(const double[]) const; ///< evaluation function pointer type
    evaluate_t evaluate_ptr{};                                 ///< evaluation function pointer
    std::vector<std::vector<double>> oshift;                   ///< shift vectors
    std::vector<std::vector<std::vector<double>>> rotate_m;    ///< rotation matrices
    double chebyshev_v{};                                      ///< chebyshev function value
    double hilbert_v[10][10]{};                                ///< hilbert matrix

#ifdef SSCE_CUDA_VERSION
    void cuda_init(size_t device_id) override; ///< CUDA initialization function
    std::vector<double *> cuda_rotate;         ///< CUDA device pointers for rotation matrices
#endif

    void add_info();    ///< add static info entries
    void load_matrix(); ///< load rotation matrices from file
    void load_shift();  ///< load shift vectors from file

    /**
     * @brief Shift the input vector by the stored shift vector.
     * @tparam cf Index of the shift vector to use.
     * @param x Input vector.
     * @param z Output vector (shifted).
     */
    template <size_t cf> void shift(const double x[], double z[]) const;

    /**
     * @brief Rotate the input vector using the stored rotation matrix.
     * @tparam cf Index of the rotation matrix to use.
     * @param x Input vector.
     * @param z Output vector (rotated).
     */
    template <size_t cf> void rotate(const double x[], double z[]) const;

    /**
     * @brief Shift and/or rotate the input vector based on template parameters.
     * @tparam cf Index of the shift/rotation to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param z Output vector (transformed).
     * @param shift_rate Scaling factor for shifting.
     */
    template <size_t cf, bool fs, bool fr>
    void shift_rotate(const double x[], double z[], double shift_rate) const;

    /**
     * @brief chebyshev function implementation.
     * @param x Input vector.
     * @return Fitness value for the chebyshev function.
     */
    double chebyshev(const double x[]) const;

    /**
     * @brief hilbert function implementation.
     * @param x Input vector.
     * @return Fitness value for the hilbert function.
     */
    double hilbert(const double x[]) const;

    /**
     * @brief lennard_jones function implementation.
     * @param x Input vector.
     * @return Fitness value for the lennard_jones function.
     */
    double lennard_jones(const double x[]) const;

    /**
     * @brief rastrigin function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the rastrigin function.
     */
    template <size_t cf, bool fs, bool fr> double rastrigin(const double x[]) const;

    /**
     * @brief griewank function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the griewank function.
     */
    template <size_t cf, bool fs, bool fr> double griewank(const double x[]) const;

    /**
     * @brief weierstrass function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the weierstrass function.
     */
    template <size_t cf, bool fs, bool fr> double weierstrass(const double x[]) const;

    /**
     * @brief schwefel function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the schwefel function.
     */
    template <size_t cf, bool fs, bool fr> double schwefel(const double x[]) const;

    /**
     * @brief escaffer6 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the escaffer6 function.
     */
    template <size_t cf, bool fs, bool fr> double escaffer6(const double x[]) const;

    /**
     * @brief happycat function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the happycat function.
     */
    template <size_t cf, bool fs, bool fr> double happycat(const double x[]) const;

    /**
     * @brief ackley function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the ackley function.
     */
    template <size_t cf, bool fs, bool fr> double ackley(const double x[]) const;

    using core::problem::set_D;
};

} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_CEC19_H
