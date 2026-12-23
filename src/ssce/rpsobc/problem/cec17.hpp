/**
 * @file        cec17.hpp
 * @author      Original: Noor Awad; Reimplemented: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2013; Reimplemented: 2026 Borko Boškovi
 *
 * @note        Based on code from "CEC" by Noor Awad
 *              Original source: https://github.com/P-N-Suganthan/CEC2017-BoundContrained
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

#ifndef SSCE_RPSOBC_PROBLEM_CEC17_H
#define SSCE_RPSOBC_PROBLEM_CEC17_H

#include <numbers>

#include "ssce/core/rpsobc/evaluator/evaluator.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {
namespace cec17util {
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
} // namespace cec17util

/**
 * @brief CEC 2017 benchmark functions implementation.
 *
 * This class implements the CEC 2017 benchmark functions,
 * a widely used set of test problems for evaluating optimization algorithms.
 */
class cec17 : public core::rpsobc::problem {
  public:
    /**
     * @brief Default constructor.
     */
    cec17();

    /**
     * @brief Copy constructor.
     */
    cec17(const cec17 &cec);

    /**
     * @brief Destructor.
     */
    cec17(const std::string &name, const std::string &desc);

    /**
     * @brief Destructor.
     */
    ~cec17() override {
#ifdef SSCE_CUDA_VERSION
        cuda_free(cuda_rotate);
        cuda_free(cuda_shuffle);
#endif
    }

    /**
     * @brief Assignment is disabled, because device memory has a single owner.
     */
    cec17 &operator=(const cec17 &) = delete;

    /**
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<cec17>(*this);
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
     * @brief Register problem-specific options.
     */
    void register_options(cxxopts::Options &options) override;

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Evaluate a batch of individuals on GPU. This function should be overridden to provide
     * CUDA evaluation support.
     * @param d_x Pointer to device memory containing the input solutions (size: n * D).
     * @param d_f Pointer to device memory where the output fitness values should be written (size:
     * n).
     * @param n Number of individuals to evaluate (size of the batch).
     * @param stream CUDA stream to use for the evaluation kernel.
     */
    void cuda_evaluate(const double *d_x, double *d_f, size_t n,
                       cudaStream_t stream) const override;
#endif

    /**
     * @brief Set the function index to evaluate.
     * @param f Function index.
     */
    void set_fun(const size_t f) { fun = f; }

    void add_info(); ///< Add static info entries

    void init() override; ///< Problem initialization

    /**
     *  @brief Test the evaluation implementation against known optimal configurations.
     *  @return True if the evaluation implementation passed the tests, false otherwise.
     */
    [[nodiscard]] bool test() const override;

    /**
     *  @brief Get the shift vectors used in the benchmark functions.
     *  @return 2D vector containing the shift vectors for each function.
     */
    [[nodiscard]] std::vector<std::vector<double>> get_oshift() const { return oshift; }

  protected:
    size_t fun;      ///< Function index
    std::string dir; ///< Directory for data files
    typedef double (cec17::*evaluate_t)(
        const double[]) const;               ///< pointer to evaluation member function
    evaluate_t evaluate_ptr{};               ///< evaluation function pointer
    std::vector<std::vector<double>> oshift; ///< shift vectors
    std::vector<std::vector<std::vector<double>>> rotate_m; ///< rotation matrices
    std::vector<std::vector<size_t>> shuffle_v;             ///< shuffle vectors

#ifdef SSCE_CUDA_VERSION
    void cuda_init(size_t device_id) override; ///< CUDA initialization function
    std::vector<double *> cuda_rotate;         ///< Device pointers for rotation matrices
    std::vector<size_t *> cuda_shuffle;        ///< Device pointers for shuffle vectors
#endif
    virtual void load_matrix();  ///< Load rotation matrices from file
    virtual void load_shift();   ///< Load shift vectors from file
    virtual void load_shuffle(); ///< Load shuffle vectors from file

    /**
     * @brief Calculate size based on a fraction of D.
     * @param x Fractional value.
     * @return Size as a fraction of D.
     */
    [[nodiscard]] size_t size(const double x) const {
        return static_cast<size_t>(std::ceil(x * static_cast<double>(get_D())));
    }

    /**
     * @brief Shift the input vector.
     * @tparam cf Index of the shift vector to use.
     * @param x Input vector.
     * @param z Output shifted vector.
     */
    template <size_t cf> void shift(const double x[], double z[]) const;

    /**
     * @brief Rotate the input vector.
     * @tparam cf Index of the rotation matrix to use.
     * @param x Input vector.
     * @param z Output rotated vector.
     * @param D Dimension size.
     */
    template <size_t cf> void shift(const double x[], double z[], size_t D) const;

    /**
     * @brief Rotate the input vector.
     * @tparam cf Index of the rotation matrix to use.
     * @param x Input vector.
     * @param z Output rotated vector.
     */
    template <size_t cf> void rotate(const double x[], double z[]) const;

    /**
     * @brief Rotate the input vector.
     * @tparam cf Index of the rotation matrix to use.
     * @param x Input vector.
     * @param z Output rotated vector.
     * @param D Dimension size.
     */
    template <size_t cf> void rotate(const double x[], double z[], size_t D) const;

    /**
     * @brief Shift and rotate the input vector.
     * @tparam cf Index of the shift/rotation to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param z Output transformed vector.
     * @param shift_rate Scaling factor for shifting.
     */
    template <size_t cf, bool fs, bool fr>
    void shift_rotate(const double x[], double z[], double shift_rate) const;

    /**
     * @brief Shift and rotate the input vector.
     * @tparam cf Index of the shift/rotation to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param z Output transformed vector.
     * @param shift_rate Scaling factor for shifting.
     * @param D Dimension size.
     */
    template <size_t cf, bool fs, bool fr>
    void shift_rotate(const double x[], double z[], double shift_rate, size_t D) const;

    /**
     * @brief Composition function for combining multiple benchmark functions.
     * @param x Input vector.
     * @param delta Scaling factors for each component function.
     * @param bias Bias values for each component function.
     * @param fit Fitness values for each component function.
     * @return Combined fitness value.
     */
    double composition(const double x[], const std::vector<double> &delta,
                       const std::vector<double> &bias, std::vector<double> &fit) const;

    /**
     * @brief bent_cigar function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the bent_cigar function.
     */
    template <size_t cf, bool fs, bool fr> double bent_cigar(const double x[]) const;

    /**
     * @brief sum_diff_pow function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the sum_diff_pow function.
     */
    template <size_t cf, bool fs, bool fr> double sum_diff_pow(const double x[]) const;

    /**
     * @brief zakharov function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the zakharov function.
     */
    template <size_t cf, bool fs, bool fr> double zakharov(const double x[]) const;

    /**
     * @brief zakharov function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the zakharov function.
     */
    template <size_t cf, bool fs, bool fr> double zakharov(const double x[], size_t D) const;

    /**
     * @brief rosenbrock function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the rosenbrock function.
     */
    template <size_t cf, bool fs, bool fr> double rosenbrock(const double x[]) const;

    /**
     * @brief rosenbrock function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the rosenbrock function.
     */
    template <size_t cf, bool fs, bool fr> double rosenbrock(const double x[], size_t D) const;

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
     * @brief rastrigin function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the rastrigin function.
     */
    template <size_t cf, bool fs, bool fr> double rastrigin(const double x[], size_t D) const;

    /**
     * @brief schaffer_F7 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the schaffer_F7 function.
     */
    template <size_t cf, bool fs, bool fr> double schaffer_F7(const double x[]) const;

    /**
     * @brief schaffer_F7 function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the schaffer_F7 function.
     */
    template <size_t cf, bool fs, bool fr> double schaffer_F7(const double x[], size_t D) const;

    /**
     * @brief bi_rastrigin function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the bi_rastrigin function.
     */
    template <size_t cf, bool fs, bool fr> double bi_rastrigin(const double x[]) const;

    /**
     * @brief bi_rastrigin function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the bi_rastrigin function.
     */
    template <size_t cf, bool fs, bool fr> double bi_rastrigin(const double x[], size_t D) const;

    /**
     * @brief step_rastrigin function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the step_rastrigin function.
     */
    template <size_t cf, bool fs, bool fr> double step_rastrigin(const double x[]) const;

    /**
     * @brief levy function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the levy function.
     */
    template <size_t cf, bool fs, bool fr> double levy(const double x[]) const;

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
     * @brief schwefel function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the schwefel function.
     */
    template <size_t cf, bool fs, bool fr> double schwefel(const double x[], size_t D) const;

    /**
     * @brief ellipsoidal function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the ellipsoidal function.
     */
    template <size_t cf, bool fs, bool fr> double ellipsoidal(const double x[]) const;

    /**
     * @brief ellipsoidal function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the ellipsoidal function.
     */
    template <size_t cf, bool fs, bool fr> double ellipsoidal(const double x[], size_t D) const;

    /**
     * @brief bent_cigar function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the bent_cigar function.
     */
    template <size_t cf, bool fs, bool fr> double bent_cigar(const double x[], size_t D) const;

    /**
     * @brief ackley function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the ackley function.
     */
    template <size_t cf, bool fs, bool fr> double ackley(const double x[], size_t D) const;

    /**
     * @brief ackley function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the ackley function.
     */
    template <size_t cf, bool fs, bool fr> double ackley(const double x[]) const;

    /**
     * @brief hgbat function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the hgbat function.
     */
    template <size_t cf, bool fs, bool fr> double hgbat(const double x[], size_t D) const;

    /**
     * @brief hgbat function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hgbat function.
     */
    template <size_t cf, bool fs, bool fr> double hgbat(const double x[]) const;

    /**
     * @brief escaffer6 function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the escaffer6 function.
     */
    template <size_t cf, bool fs, bool fr> double escaffer6(const double x[], size_t D) const;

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
     * @brief katsuura function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the katsuura function.
     */
    template <size_t cf, bool fs, bool fr> double katsuura(const double x[], size_t D) const;

    /**
     * @brief grie_rosen function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the grie_rosen function.
     */
    template <size_t cf, bool fs, bool fr> double grie_rosen(const double x[], size_t D) const;

    /**
     * @brief discus function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the discus function.
     */
    template <size_t cf, bool fs, bool fr> double discus(const double x[], size_t D) const;

    /**
     * @brief discus function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the discus function.
     */
    template <size_t cf, bool fs, bool fr> double discus(const double x[]) const;

    /**
     * @brief weierstrass function implementation with dimension parameter.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @param D Dimension size.
     * @return Fitness value for the weierstrass function.
     */
    template <size_t cf, bool fs, bool fr> double weierstrass(const double x[], size_t D) const;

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
     * @brief griewank function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the griewank function.
     */
    template <size_t cf, bool fs, bool fr> double griewank(const double x[]) const;

    /**
     * @brief hybrid1 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid1 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid1(const double x[]) const;

    /**
     * @brief hybrid2 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid2 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid2(const double x[]) const;

    /**
     * @brief hybrid3 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid3 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid3(const double x[]) const;

    /**
     * @brief hybrid4 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid4 function.
     */

    template <size_t cf, bool fs, bool fr> double hybrid4(const double x[]) const;

    /**
     * @brief hybrid5 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid5 function.
     */

    template <size_t cf, bool fs, bool fr> double hybrid5(const double x[]) const;

    /**
     * @brief hybrid6 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid6 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid6(const double x[]) const;

    /**
     * @brief hybrid7 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid7 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid7(const double x[]) const;

    /**
     * @brief hybrid8 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid8 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid8(const double x[]) const;

    /**
     * @brief hybrid9 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid9 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid9(const double x[]) const;

    /**
     * @brief hybrid10 function implementation.
     * @tparam cf Index of the composite function to use.
     * @tparam fs Whether to apply shifting.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the hybrid10 function.
     */
    template <size_t cf, bool fs, bool fr> double hybrid10(const double x[]) const;

    /**
     * @brief composite1 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite1 function.
     */
    template <bool fr> double composite1(const double x[]) const;

    /**
     * @brief composite2 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite2 function.
     */
    template <bool fr> double composite2(const double x[]) const;

    /**
     * @brief composite3 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite3 function.
     */
    template <bool fr> double composite3(const double x[]) const;

    /**
     * @brief composite4 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite4 function.
     */
    template <bool fr> double composite4(const double x[]) const;

    /**
     * @brief composite5 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite5 function.
     */
    template <bool fr> double composite5(const double x[]) const;

    /**
     * @brief composite6 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite6 function.
     */
    template <bool fr> double composite6(const double x[]) const;

    /**
     * @brief composite7 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite7 function.
     */
    template <bool fr> double composite7(const double x[]) const;

    /**
     * @brief composite8 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite8 function.
     */
    template <bool fr> double composite8(const double x[]) const;

    /**
     * @brief composite9 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite9 function.
     */
    template <bool fr> double composite9(const double x[]) const;

    /**
     * @brief composite10 function implementation.
     * @tparam fr Whether to apply rotation.
     * @param x Input vector.
     * @return Fitness value for the composite10 function.
     */
    template <bool fr> double composite10(const double x[]) const;
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_CEC17_H
