/**
 * @file        cec13lsgo.hpp
 * @author      Original: Daniel Molina; Modifications: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2013–2016; Modifications: 2026
 *
 * @note        Based on code from "cec2013lsgo" by Daniel Molina
 *              Original source: https://github.com/dmolina/cec2013lsgo
 *              License: GPL-3.0-only (see original LICENSE)
 *
 * @copyright   Original (c) 2013–2016 Daniel Molina;
 *              Modifications (c) 2026 Borko Bošković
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

#ifndef SSCE_RPSOBC_PROBLEM_CEC13LSGO_H
#define SSCE_RPSOBC_PROBLEM_CEC13LSGO_H

#include "ssce/core/algorithm.hpp"
#include "ssce/core/rpsobc/problem.hpp"

namespace ssce::rpsobc::problem {
/**
 * @brief CEC 2013 Large Scale Global Optimization benchmark functions implementation.
 *
 * This class implements the CEC 2013 Large Scale Global Optimization benchmark functions,
 * a widely used set of test problems for evaluating optimization algorithms on large-scale
 * problems.
 */
class cec13lsgo final : public core::rpsobc::problem {
  public:
    /***
     * @brief Default constructor.
     */
    cec13lsgo();

    /**
     * @brief Copy constructor.
     */
    cec13lsgo(const cec13lsgo &cec);

    /***
     * @brief Destructor.
     */
    ~cec13lsgo() override {
#ifdef SSCE_CUDA_VERSION
        cuda_free(cuda_r100);
#endif
    }

    /***
     * @brief Assignment is disabled, because device memory has a single owner.
     */
    cec13lsgo &operator=(const cec13lsgo &) = delete;

    /***
     * @brief Create a polymorphic clone of this problem instance.
     */
    [[nodiscard]] std::unique_ptr<core::problem> clone() const override {
        return std::make_unique<cec13lsgo>(*this);
    }

    /**
     * @brief Benchmark the algorithm on this problem.
     * @param alg Algorithm instance to benchmark.
     * @param to_do Vector of runs to perform, where each run can contains a problem instance and an
     * algorithm instance.
     */
    void benchmark(std::shared_ptr<core::algorithm> alg, std::vector<run_t> &to_do) const override;

    /**
     * @brief Evaluate a single individual.
     * @param x Pointer to an array of length D (get_D()).
     * @return fitness value for the given individual.
     */
    double cpu_evaluate(const double x[]) const override;

    /**
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

    /**
     * @brief Set the function number to be used in evaluation.
     * @param f Function number (1-15).
     */
    void set_fun(const size_t f) { fun = f; }

    /**
     * @brief Test the evaluation implementation against known optimal configurations.
     * @return bool indicating whether the evaluation implementation passed the tests (true) or
     * failed (false).
     */
    bool test() const override;

    std::vector<double> get_optimum() const { return optimum; } /**< Get the optimum vector. */
  private:
    unsigned int fun;                             /***< Function number */
    std::vector<double> optimum;                  /***< Optimum vector */
    std::vector<int> permutation;                 /***< Permutation vector */
    std::vector<std::vector<double>> r25;         /***< Rotation matrix for size 25 */
    std::vector<std::vector<double>> r50;         /***< Rotation matrix for size 50 */
    std::vector<std::vector<double>> r100;        /***< Rotation matrix for size 100 */
    std::vector<int> s;                           /***< Subcomponent sizes */
    std::vector<double> w;                        /***< Weights for subcomponents */
    unsigned int s_size{};                        /***< Number of subcomponents */
    unsigned int overlap{};                       /***< Overlap size */
    std::vector<std::vector<double>> ovector_vec; /***< Offset vectors for subcomponents */
    std::string dir;                              /***< Directory for data files */
    typedef double (cec13lsgo::*evaluate_t)(
        const double x[]) const; /**< Evaluation function pointer type */
    evaluate_t evaluate_ptr{};   /***< Evaluation function pointer */

#ifdef SSCE_CUDA_VERSION
    void cuda_init(const size_t device_id) override; /***< Initialize CUDA device resources. */

    void cuda_evaluate(const double *d_x, double *d_f, size_t n,
                       cudaStream_t stream) const override; /***< Launch CUDA evaluation. */
#endif
    void parameters();    /***< Set problem parameters */
    void init() override; /***< Initialize problem parameters */

    static int sign(const double x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }
    static double hat(const double x) { return (x == 0) ? 0 : std::log(std::abs(x)); }
    static double c1(const double x) { return (x > 0) ? 10 : 5.5; }
    static double c2(const double x) { return (x > 0) ? 7.9 : 3.1; }

    /*** Load data functions ***/
    void load_optimum();

    void load_permutation();

    void load_R(const std::vector<size_t> &v);

    void load_S();

    void load_W();

    void load_ovector_vec();

    /*** Transformation and evaluation functions ***/
    static void transform_osz(std::vector<double> &x);

    /***
     * @brief Asymmetric transformation.
     * @param x Input vector to be transformed.
     * @param beta Asymmetry parameter.
     */
    static void transform_asy(std::vector<double> &x, double beta);

    /***
     * @brief Lambda transformation.
     * @param x Input vector to be transformed.
     * @param alpha Scaling parameter.
     */
    static void lambda(std::vector<double> &x, double alpha);

    /***
     * @brief Multiply a vector by a matrix.
     * @param v Input vector.
     * @param m Input matrix.
     * @param r Resulting vector after multiplication.
     */
    static void multiply(const std::vector<double> &v, const std::vector<std::vector<double>> &m,
                         std::vector<double> &r);

    /***
     * @brief Rotate a vector using the i-th rotation matrix.
     * @param i Index of the rotation matrix to use.
     * @param c Current index in the permutation vector.
     * @param x Input vector.
     * @param r Resulting rotated vector.
     */
    void rotate_vector(size_t i, size_t &c, const std::vector<double> &x,
                       std::vector<double> &r) const;

    /***
     * @brief Rotate a vector using the i-th rotation matrix with conforming overlap.
     * @param i Index of the rotation matrix to use.
     * @param c Current index in the permutation vector.
     * @param x Input vector.
     * @param r Resulting rotated vector.
     */
    void rotate_vector_conform(size_t i, size_t &c, const std::vector<double> &x,
                               std::vector<double> &r) const;

    /***
     * @brief Rotate a vector using the i-th rotation matrix with conflicting overlap.
     * @param i Index of the rotation matrix to use.
     * @param c Current index in the permutation vector.
     * @param x Input vector.
     * @param r Resulting rotated vector.
     */
    void rotate_vector_conflict(size_t i, size_t &c, const std::vector<double> &x,
                                std::vector<double> &r) const;

    /*** Individual benchmark functions ***/
    static double elliptic(std::vector<double> &x);

    static double rastrigin(std::vector<double> &x);

    static double ackley(std::vector<double> &x);

    static double schwefel(std::vector<double> &x);

    static double sphere(const std::vector<double> &x);

    static double rosenbrock(const std::vector<double> &x);

    double f1(const double x[]) const;

    double f2(const double x[]) const;

    double f3(const double x[]) const;

    double f4(const double x[]) const;

    double f5(const double x[]) const;

    double f6(const double x[]) const;

    double f7(const double x[]) const;

    double f8(const double x[]) const;

    double f9(const double x[]) const;

    double f10(const double x[]) const;

    double f11(const double x[]) const;

    double f12(const double x[]) const;

    double f13(const double x[]) const;

    double f14(const double x[]) const;

    double f15(const double x[]) const;

    using core::problem::set_D;
#ifdef SSCE_CUDA_VERSION
    std::vector<double *>
        cuda_r100; /***< Per-device read-only buffers for the 100x100 rotation matrix. */
#endif
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_CEC13LSGO_H
