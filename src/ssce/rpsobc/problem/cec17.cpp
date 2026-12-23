/**
 * @file        cec17.cpp
 * @author      Original: Noor Awad; Reimplemented: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2013; Reimplemented: 2026
 *
 * @note        Based on code from "CEC" by Noor Awad
 *              Original source: https://github.com/P-N-Suganthan/CEC2017-BoundContrained
 *              Permission to reimplement and redistribute under GPL-3.0 has been explicitly
 *              granted by Prof. P.-N. Suganthan.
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

#include "cec17.hpp"
#include "data_dir.hpp"
#include <fstream>

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
cec17::cec17()
    : problem("CEC17", "CEC Single Objective Bound Constrained Numerical Optimization"), fun(1),
      dir(default_data_dir()) {
    add_info();
}

cec17::cec17(const cec17 &cec) : problem(cec), fun(cec.fun), dir(cec.dir) { add_info(); }

cec17::cec17(const std::string &name, const std::string &desc)
    : problem(name, desc), fun(1), dir(default_data_dir()) {}

void cec17::add_info() {
    interface::add_info(
        "Tech. rep. 2017",
        std::string("N. H. Awad, M. Z. Ali, B. Y. Q. J. J. Liang, and P. N. Suganthan, ") +
            "Problem Definitions and Evaluation Criteria for the CEC 2017 Special Session and " +
            "Competition on Single Objective Bound Constrained Real-Parameter Numerical " +
            "Optimization, Nanyang Technological University, Singapore, Tech. Rep., November " +
            "2016.");
    interface::add_info("Reference implementation",
                        "https://github.com/P-N-Suganthan/CEC2017-BoundContrained.git");
}

void cec17::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    add_option(options, "fun", "Function number", fun, "1");
    add_option(options, "dir", "Directory of data", dir, default_data_dir());
    register_D(options, "10");
}

double cec17::cpu_evaluate(const double x[]) const {
    return (this->*evaluate_ptr)(x) + get_bkt_fitness();
}

void cec17::load_matrix() {
    const size_t D = get_D();
    const std::string name =
        dir + "/cec17/M_" + std::to_string(fun) + "_D" + std::to_string(D) + ".txt";
    std::ifstream file(name);
    if (!file.is_open())
        throw std::runtime_error("Cannot open input file: " + name);
    if (fun <= 20) {
        rotate_m = std::vector(1, std::vector(D, std::vector<double>(D)));
        for (size_t i = 0; i < D; i++) {
            for (size_t j = 0; j < D; j++) {
                file >> rotate_m[0][i][j];
            }
        }
    } else {
        constexpr size_t cf_num = 10;
        rotate_m = std::vector(cf_num, std::vector(D, std::vector<double>(D)));
        for (size_t i = 0; i < cf_num; i++) {
            for (size_t j = 0; j < get_D(); j++) {
                for (size_t k = 0; k < get_D(); k++)
                    file >> rotate_m[i][j][k];
            }
        }
    }
    file.close();
}

void cec17::load_shift() {
    const size_t D = get_D();
    const std::string name = dir + "/cec17/shift_data_" + std::to_string(fun) + ".txt";
    std::ifstream file(name);
    if (!file.is_open())
        throw std::runtime_error("Cannot open input file: " + name);
    if (fun <= 20) {
        oshift = std::vector(1, std::vector<double>(D));
        for (size_t i = 0; i < D; i++)
            file >> oshift[0][i];
    } else {
        constexpr size_t cf_num = 10;
        oshift = std::vector(cf_num, std::vector<double>(D));
        for (size_t i = 0; i < cf_num; i++) {
            for (size_t j = 0; j < D; j++)
                file >> oshift[i][j];
            file.ignore(10000, '\n');
        }
    }
    file.close();
}

void cec17::load_shuffle() {
    const size_t D = get_D();
    const std::string name =
        dir + "/cec17/shuffle_data_" + std::to_string(fun) + "_D" + std::to_string(D) + ".txt";
    if (fun >= 11 && fun <= 20) {
        std::ifstream file(name);
        if (!file.is_open())
            throw std::runtime_error("Cannot open input file: " + name);
        shuffle_v = std::vector(1, std::vector<size_t>(D));
        for (size_t i = 0; i < D; i++)
            file >> shuffle_v[0][i];
        file.close();
    } else if (fun == 29 || fun == 30) {
        std::ifstream file(name);
        if (!file.is_open())
            throw std::runtime_error("Cannot open input file: " + name);
        constexpr size_t cf_num = 10;
        shuffle_v = std::vector(cf_num, std::vector<size_t>(D));
        for (size_t i = 0; i < cf_num; i++) {
            for (size_t j = 0; j < D; j++)
                file >> shuffle_v[i][j];
        }
        file.close();
    }
}

void cec17::init() {
    if (get_D() != 10 && get_D() != 30 && get_D() != 50 && get_D() != 100)
        throw std::runtime_error("CEC'17 test functions are only defined for D=10, 30, 50, 100.");
    set_min(std::vector<double>(get_D(), -100));
    set_max(std::vector<double>(get_D(), 100));
    load_matrix();
    load_shift();
    load_shuffle();
    set_bkt_fitness(static_cast<double>(fun) * 100.0);
    switch (fun) {
    case (1): {
        evaluate_ptr = &cec17::bent_cigar<0, true, true>;
        break;
    }
    case (2): {
        evaluate_ptr = &cec17::sum_diff_pow<0, true, true>;
        break;
    }
    case (3): {
        evaluate_ptr = &cec17::zakharov<0, true, true>;
        break;
    }
    case (4): {
        evaluate_ptr = &cec17::rosenbrock<0, true, true>;
        break;
    }
    case (5): {
        evaluate_ptr = &cec17::rastrigin<0, true, true>;
        break;
    }
    case (6): {
        evaluate_ptr = &cec17::schaffer_F7<0, true, false>;
        break;
    }
    case (7): {
        evaluate_ptr = &cec17::bi_rastrigin<0, true, true>;
        break;
    }
    case (8): {
        evaluate_ptr = &cec17::step_rastrigin<0, true, true>;
        break;
    }
    case (9): {
        evaluate_ptr = &cec17::levy<0, true, true>;
        break;
    }
    case (10): {
        evaluate_ptr = &cec17::schwefel<0, true, true>;
        break;
    }
    case (11): {
        evaluate_ptr = &cec17::hybrid1<0, true, true>;
        break;
    }
    case (12): {
        evaluate_ptr = &cec17::hybrid2<0, true, true>;
        break;
    }
    case (13): {
        evaluate_ptr = &cec17::hybrid3<0, true, true>;
        break;
    }
    case (14): {
        evaluate_ptr = &cec17::hybrid4<0, true, true>;
        break;
    }
    case (15): {
        evaluate_ptr = &cec17::hybrid5<0, true, true>;
        break;
    }
    case (16): {
        evaluate_ptr = &cec17::hybrid6<0, true, true>;
        break;
    }
    case (17): {
        evaluate_ptr = &cec17::hybrid7<0, true, true>;
        break;
    }
    case (18): {
        evaluate_ptr = &cec17::hybrid8<0, true, true>;
        break;
    }
    case (19): {
        evaluate_ptr = &cec17::hybrid9<0, true, true>;
        break;
    }
    case (20): {
        evaluate_ptr = &cec17::hybrid10<0, true, true>;
        break;
    }
    case (21): {
        evaluate_ptr = &cec17::composite1<true>;
        break;
    }
    case (22): {
        evaluate_ptr = &cec17::composite2<true>;
        break;
    }
    case (23): {
        evaluate_ptr = &cec17::composite3<true>;
        break;
    }
    case (24): {
        evaluate_ptr = &cec17::composite4<true>;
        break;
    }
    case (25): {
        evaluate_ptr = &cec17::composite5<true>;
        break;
    }
    case (26): {
        evaluate_ptr = &cec17::composite6<true>;
        break;
    }
    case (27): {
        evaluate_ptr = &cec17::composite7<true>;
        break;
    }
    case (28): {
        evaluate_ptr = &cec17::composite8<true>;
        break;
    }
    case (29): {
        evaluate_ptr = &cec17::composite9<true>;
        break;
    }
    case (30): {
        evaluate_ptr = &cec17::composite10<true>;
        break;
    }
    default: {
        throw std::runtime_error("CEC'17 function number: " + std::to_string(fun));
    }
    }
    problem::init();
}

void cec17::benchmark(const std::shared_ptr<core::algorithm> alg, std::vector<run_t> &to_do) const {
    for (const auto D : {100, 50, 30, 10}) {
        const double max_nfes = 10000 * D;
        for (size_t f = 1; f <= 30; f++) {
            for (size_t run = 1; run <= 51; run++) {
                auto a = alg->clone();
                std::unique_ptr<cec17> p(dynamic_cast<cec17 *>(this->clone().release()));
                p->set_fun(f);
                p->set_D(D);
                a->set_nfes_lmt(static_cast<size_t>(max_nfes));
                a->set_log_level(1);
                a->set_bkt(true);
                p->set_epsilon(1e-8);
                a->set_precision(16);
                a->set_sampling_nfes(
                    {static_cast<size_t>(0.01 * max_nfes), static_cast<size_t>(0.02 * max_nfes),
                     static_cast<size_t>(0.03 * max_nfes), static_cast<size_t>(0.05 * max_nfes),
                     static_cast<size_t>(0.1 * max_nfes), static_cast<size_t>(0.2 * max_nfes),
                     static_cast<size_t>(0.3 * max_nfes), static_cast<size_t>(0.4 * max_nfes),
                     static_cast<size_t>(0.5 * max_nfes), static_cast<size_t>(0.6 * max_nfes),
                     static_cast<size_t>(0.7 * max_nfes), static_cast<size_t>(0.8 * max_nfes),
                     static_cast<size_t>(0.9 * max_nfes), static_cast<size_t>(max_nfes)});
                a->set_seed(run);
                to_do.emplace_back(run_t{run,
                                         std::move(p),
                                         std::move(a),
                                         "fun" + std::to_string(f) + "_D" + std::to_string(D),
                                         {{"fun", f}}});
            }
        }
    }
}

template <size_t cf> void cec17::shift(const double x[], double z[], const size_t D) const {
    for (size_t i = 0; i < D; i++)
        z[i] = x[i] - oshift[cf][i];
}

template <size_t cf> void cec17::shift(const double x[], double z[]) const {
    for (size_t i = 0; i < get_D(); i++)
        z[i] = x[i] - oshift[cf][i];
}

template <size_t cf> void cec17::rotate(const double x[], double z[]) const {
    const size_t D = get_D();
    for (size_t i = 0; i < D; i++) {
        z[i] = 0;
        for (size_t j = 0; j < D; j++)
            z[i] += x[j] * rotate_m[cf][i][j];
    }
}

template <size_t cf> void cec17::rotate(const double x[], double z[], const size_t D) const {
    for (size_t i = 0; i < D; i++) {
        z[i] = 0;
        for (size_t j = 0; j < D; j++)
            z[i] += x[j] * rotate_m[cf][i][j];
    }
}

template <size_t cf, bool fs, bool fr>
void cec17::shift_rotate(const double x[], double z[], const double shift_rate) const {
    const size_t D = get_D();
    if (fs) {
        if (fr) {
            std::vector<double> y(D);
            shift<cf>(x, y.data());
            for (auto &v : y)
                v = v * shift_rate;
            rotate<cf>(y.data(), z);
        } else {
            shift<cf>(x, z);
            for (size_t i = 0; i < D; i++)
                z[i] = z[i] * shift_rate;
        }
    } else {
        if (fr) {
            std::vector<double> y(D);
            for (size_t i = 0; i < D; i++)
                y[i] = x[i] * shift_rate;
            rotate<cf>(y.data(), z);
        } else {
            for (size_t i = 0; i < D; i++)
                z[i] = x[i] * shift_rate;
        }
    }
}

template <size_t cf, bool fs, bool fr>
void cec17::shift_rotate(const double x[], double z[], const double shift_rate,
                         const size_t D) const {
    if (fs) {
        if (fr) {
            std::vector<double> y(D);
            shift<cf>(x, y.data(), D);
            for (auto &v : y)
                v = v * shift_rate;
            rotate<cf>(y.data(), z, D);
        } else {
            shift<cf>(x, z, D);
            for (size_t i = 0; i < D; i++)
                z[i] = z[i] * shift_rate;
        }
    } else {
        if (fr) {
            std::vector<double> y(D);
            for (size_t i = 0; i < D; i++)
                y[i] = x[i] * shift_rate;
            rotate<cf>(y.data(), z, D);
        } else {
            for (size_t i = 0; i < D; i++)
                z[i] = x[i] * shift_rate;
        }
    }
}

double cec17::composition(const double x[], const std::vector<double> &delta,
                          const std::vector<double> &bias, std::vector<double> &fit) const {
    const size_t D = get_D();
    std::vector<double> w(fit.size());
    double w_max = 0, w_sum = 0, fitness = 0;
    for (size_t i = 0; i < fit.size(); i++) {
        fit[i] += bias[i];
        w[i] = 0;
        for (size_t j = 0; j < D; j++)
            w[i] += (x[j] - oshift[i][j]) * (x[j] - oshift[i][j]);
        if (w[i] != 0)
            w[i] = std::sqrt(1.0 / w[i]) *
                   std::exp(-w[i] / 2.0 / static_cast<double>(D) / (delta[i] * delta[i]));
        else
            w[i] = std::numeric_limits<double>::max();
        if (w[i] > w_max)
            w_max = w[i];
    }
    for (size_t i = 0; i < fit.size(); i++)
        w_sum = w_sum + w[i];
    if (w_max == 0) {
        for (size_t i = 0; i < fit.size(); i++)
            w[i] = 1;
        w_sum = static_cast<double>(fit.size());
    }
    for (size_t i = 0; i < fit.size(); i++)
        fitness = fitness + w[i] / w_sum * fit[i];
    return fitness;
}

template <size_t cf, bool fs, bool fr> double cec17::bent_cigar(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    double f = z[0] * z[0];
    for (size_t i = 1; i < D; i++)
        f += 1e+06 * z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr>
double cec17::bent_cigar(const double x[], const size_t D) const {
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    double f = z[0] * z[0];
    for (size_t i = 1; i < D; i++)
        f += 1e+06 * z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr> double cec17::sum_diff_pow(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    double f = 0;
    for (size_t i = 0; i < D; i++)
        f += cec17util::fast_pow((abs(z[i])), (i + 1));
    return f;
}

template <size_t cf, bool fs, bool fr> double cec17::zakharov(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    double sum1 = 0, sum2 = 0;
    for (size_t i = 0; i < D; i++) {
        sum1 = sum1 + z[i] * z[i];
        sum2 = sum2 + 0.5 * static_cast<double>(i + 1) * z[i];
    }
    sum2 *= sum2;
    return sum1 + sum2 + sum2 * sum2;
}

template <size_t cf, bool fs, bool fr>
double cec17::zakharov(const double x[], const size_t D) const {
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    double sum1 = 0, sum2 = 0;
    for (size_t i = 0; i < D; i++) {
        sum1 = sum1 + z[i] * z[i];
        sum2 = sum2 + 0.5 * static_cast<double>(i + 1) * z[i];
    }
    sum2 *= sum2;
    return sum1 + sum2 + sum2 * sum2;
}

template <size_t cf, bool fs, bool fr> double cec17::rosenbrock(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 2.048 / 100);
    for (size_t i = 0; i < D; i++)
        z[i] += 1;
    double f = 0;
    for (size_t i = 0; i < D - 1; i++) {
        const double tmp1 = z[i] * z[i] - z[i + 1];
        const double tmp2 = z[i] - 1;
        f += 100 * tmp1 * tmp1 + tmp2 * tmp2;
    }
    return f;
}

template <size_t cf, bool fs, bool fr>
double cec17::rosenbrock(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 2.048 / 100, D);
    for (size_t i = 0; i < D; i++)
        z[i] += 1;
    for (size_t i = 0; i < D - 1; i++) {
        const double tmp1 = z[i] * z[i] - z[i + 1];
        const double tmp2 = z[i] - 1;
        f += 100 * tmp1 * tmp1 + tmp2 * tmp2;
    }
    return f;
}

template <size_t cf, bool fs, bool fr> double cec17::rastrigin(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5.12 / 100);
    for (size_t i = 0; i < D; i++)
        f += z[i] * z[i] - 10.0 * std::cos(2.0 * std::numbers::pi * z[i]);
    return f + static_cast<double>(D) * 10.0;
}

template <size_t cf, bool fs, bool fr>
double cec17::rastrigin(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5.12 / 100, D);
    for (size_t i = 0; i < D; i++)
        f += z[i] * z[i] - 10 * std::cos(2 * std::numbers::pi * z[i]);
    return f + static_cast<double>(D) * 10;
}

template <size_t cf, bool fs, bool fr> double cec17::schaffer_F7(const double x[]) const {
    double fitness = 0;
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    shift_rotate<cf, fs, fr>(x, y.data(), 1);
    for (size_t i = 0; i < D - 1; i++) {
        z[i] = std::sqrt(y[i] * y[i] + y[i + 1] * y[i + 1]);
        const double tmp = std::sin(50.0 * std::pow(z[i], 0.2));
        fitness += std::sqrt(z[i]) + std::sqrt(z[i]) * tmp * tmp;
    }
    return fitness * fitness / static_cast<double>((D - 1) * (D - 1));
}

template <size_t cf, bool fs, bool fr>
double cec17::schaffer_F7(const double x[], const size_t D) const {
    double fitness = 0;
    std::vector<double> z(D), y(D);
    shift_rotate<cf, fs, fr>(x, y.data(), 1, D);
    for (size_t i = 0; i < D - 1; i++) {
        z[i] = std::sqrt(y[i] * y[i] + y[i + 1] * y[i + 1]);
        const double tmp = std::sin(50.0 * std::pow(z[i], 0.2));
        fitness += std::sqrt(z[i]) + std::sqrt(z[i]) * tmp * tmp;
    }
    return fitness * fitness / static_cast<double>((D - 1) * (D - 1));
}

template <size_t cf, bool fs, bool fr> double cec17::bi_rastrigin(const double x[]) const {
    double tmp, fitness;
    const size_t D = get_D();
    std::vector<double> y(D), tmp3(D), z(D);
    const double s = 1 - 1 / (2.0 * std::sqrt(D + 20) - 8.2), mu0 = 2.5, d = 1;
    const double mu1 = -std::sqrt((mu0 * mu0 - d) / s);
    if (fs)
        shift<cf>(x, y.data());
    else
        std::copy_n(x, D, y.data());
    for (size_t i = 0; i < D; i++)
        y[i] *= 10 / 100.0;
    for (size_t i = 0; i < D; i++) {
        tmp3[i] = 2 * y[i];
        if (oshift[cf][i] < 0)
            tmp3[i] *= -1;
    }
    for (size_t i = 0; i < D; i++) {
        z[i] = tmp3[i];
        tmp3[i] += mu0;
    }
    double tmp1 = 0;
    double tmp2 = 0;
    for (size_t i = 0; i < D; i++) {
        tmp = tmp3[i] - mu0;
        tmp1 += tmp * tmp;
        tmp = tmp3[i] - mu1;
        tmp2 += tmp * tmp;
    }
    tmp2 *= s;
    tmp2 += d * static_cast<double>(D);
    tmp = 0;

    if (fr) {
        rotate<cf>(z.data(), y.data());
        for (size_t i = 0; i < D; i++)
            tmp += std::cos(2.0 * std::numbers::pi * y[i]);
        if (tmp1 < tmp2)
            fitness = tmp1;
        else
            fitness = tmp2;
        fitness += 10.0 * (static_cast<double>(D) - tmp);
    } else {
        for (size_t i = 0; i < D; i++)
            tmp += std::cos(2.0 * std::numbers::pi * z[i]);
        if (tmp1 < tmp2)
            fitness = tmp1;
        else
            fitness = tmp2;
        fitness += 10.0 * (static_cast<double>(D) - tmp);
    }
    return fitness;
}

template <size_t cf, bool fs, bool fr>
double cec17::bi_rastrigin(const double x[], const size_t D) const {
    double tmp, fitness;
    std::vector<double> y(D), tmp3(D), z(D);
    const double s = 1 - 1 / (2.0 * std::sqrt(D + 20) - 8.2), mu0 = 2.5, d = 1;
    const double mu1 = -std::sqrt((mu0 * mu0 - d) / s);

    if (fs)
        shift<cf>(x, y.data(), D);
    else
        std::copy_n(x, D, y.data());
    for (size_t i = 0; i < D; i++)
        y[i] *= 10 / 100.0;
    for (size_t i = 0; i < D; i++) {
        tmp3[i] = 2 * y[i];
        if (oshift[cf][i] < 0)
            tmp3[i] *= -1;
    }
    for (size_t i = 0; i < D; i++) {
        z[i] = tmp3[i];
        tmp3[i] += mu0;
    }
    double tmp1 = 0;
    double tmp2 = 0;
    for (size_t i = 0; i < D; i++) {
        tmp = tmp3[i] - mu0;
        tmp1 += tmp * tmp;
        tmp = tmp3[i] - mu1;
        tmp2 += tmp * tmp;
    }
    tmp2 *= s;
    tmp2 += d * static_cast<double>(D);
    tmp = 0;

    if (fr) {
        rotate<cf>(z.data(), y.data(), D);
        for (size_t i = 0; i < D; i++)
            tmp += std::cos(2.0 * std::numbers::pi * y[i]);
        if (tmp1 < tmp2)
            fitness = tmp1;
        else
            fitness = tmp2;
        fitness += 10.0 * (static_cast<double>(D) - tmp);
    } else {
        for (size_t i = 0; i < D; i++)
            tmp += std::cos(2.0 * std::numbers::pi * z[i]);
        if (tmp1 < tmp2)
            fitness = tmp1;
        else
            fitness = tmp2;
        fitness += 10.0 * (static_cast<double>(D) - tmp);
    }
    return fitness;
}

template <size_t cf, bool fs, bool fr> double cec17::step_rastrigin(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double fitness = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5.12 / 100.0);
    for (size_t i = 0; i < D; i++)
        fitness += (z[i] * z[i] - 10.0 * std::cos(2.0 * std::numbers::pi * z[i]) + 10);
    return fitness;
}

template <size_t cf, bool fs, bool fr> double cec17::levy(const double x[]) const {
    double sum = 0;
    const size_t D = get_D();
    std::vector<double> z(D), w(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        w[i] = 1 + (z[i] - 1) / 4.0;
    double t1 = std::sin(std::numbers::pi * w[0]);
    t1 *= t1;
    double t2 = w[D - 1] - 1;
    double t3 = std::sin(2 * std::numbers::pi * w[D - 1]);
    t3 = t2 * t2 * (1 + t3 * t3);
    for (size_t i = 0; i < D - 1; i++) {
        t2 = (w[i] - 1) * (w[i] - 1);
        const double t4 = std::sin(std::numbers::pi * w[i] + 1);
        sum += t2 * (1 + 10 * t4 * t4);
    }
    return t1 + sum + t3;
}

template <size_t cf, bool fs, bool fr> double cec17::schwefel(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double tmp, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 10);
    for (size_t i = 0; i < D; i++) {
        z[i] += 4.209687462275036e+002;
        if (z[i] > 500) {
            f -= (500.0 - std::fmod(z[i], 500)) * std::sin(std::sqrt(500.0 - std::fmod(z[i], 500)));
            tmp = (z[i] - 500.0) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else if (z[i] < -500) {
            f -= (-500.0 + std::fmod(std::abs(z[i]), 500)) *
                 std::sin(std::sqrt(500.0 - std::fmod(std::abs(z[i]), 500)));
            tmp = (z[i] + 500) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else
            f -= z[i] * std::sin(std::sqrt(std::abs(z[i])));
    }
    return f + 4.189828872724338e+2 * static_cast<double>(D);
}

template <size_t cf, bool fs, bool fr>
double cec17::schwefel(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double tmp, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 10, D);
    for (size_t i = 0; i < D; i++) {
        z[i] += 4.209687462275036e+002;
        if (z[i] > 500) {
            f -= (500.0 - std::fmod(z[i], 500)) * std::sin(std::sqrt(500.0 - std::fmod(z[i], 500)));
            tmp = (z[i] - 500.0) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else if (z[i] < -500) {
            f -= (-500.0 + std::fmod(std::abs(z[i]), 500)) *
                 std::sin(std::sqrt(500.0 - std::fmod(std::abs(z[i]), 500)));
            tmp = (z[i] + 500) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else
            f -= z[i] * std::sin(std::sqrt(std::abs(z[i])));
    }
    return f + 4.189828872724338e+2 * static_cast<double>(D);
}

template <size_t cf, bool fs, bool fr> double cec17::ellipsoidal(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        f += std::pow(10, 6.0 * static_cast<double>(i) / static_cast<double>(D - 1)) * z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr>
double cec17::ellipsoidal(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    for (size_t i = 0; i < D; i++)
        f += std::pow(10, 6.0 * static_cast<double>(i) / static_cast<double>(D - 1)) * z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr> double cec17::ackley(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    double sum1 = 0, sum2 = 0;
    for (size_t i = 0; i < D; i++) {
        sum1 += z[i] * z[i];
        sum2 += std::cos(2.0 * std::numbers::pi * z[i]);
    }
    sum1 = -0.2 * std::sqrt(sum1 / static_cast<double>(D));
    sum2 /= static_cast<double>(D);
    return std::numbers::e - 20 * std::exp(sum1) - std::exp(sum2) + 20;
}

template <size_t cf, bool fs, bool fr>
double cec17::ackley(const double x[], const size_t D) const {
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    double sum1 = 0, sum2 = 0;
    for (size_t i = 0; i < D; i++) {
        sum1 += z[i] * z[i];
        sum2 += std::cos(2.0 * std::numbers::pi * z[i]);
    }
    sum1 = -0.2 * std::sqrt(sum1 / static_cast<double>(D));
    sum2 /= static_cast<double>(D);
    return std::numbers::e - 20 * std::exp(sum1) - std::exp(sum2) + 20;
}

template <size_t cf, bool fs, bool fr> double cec17::hgbat(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double r2 = 0, sum = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0, D);
    for (size_t i = 0; i < D; i++) {
        z[i] = z[i] - 1;
        r2 += z[i] * z[i];
        sum += z[i];
    }
    return +std::pow(std::abs(r2 * r2 - sum * sum), 2 / 4.0) +
           (0.5 * r2 + sum) / static_cast<double>(D) + 0.5;
}

template <size_t cf, bool fs, bool fr> double cec17::hgbat(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double r2 = 0, sum = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0);
    for (size_t i = 0; i < D; i++) {
        z[i] = z[i] - 1;
        r2 += z[i] * z[i];
        sum += z[i];
    }
    return std::pow(std::abs(r2 * r2 - sum * sum), 2 / 4.0) +
           (0.5 * r2 + sum) / static_cast<double>(D) + 0.5;
}

template <size_t cf, bool fs, bool fr>
double cec17::escaffer6(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double temp1, temp2, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    for (size_t i = 0; i < D - 1; i++) {
        temp1 = std::sin(std::sqrt(z[i] * z[i] + z[i + 1] * z[i + 1]));
        temp1 = temp1 * temp1;
        temp2 = 1 + 0.001 * (z[i] * z[i] + z[i + 1] * z[i + 1]);
        f += 0.5 + (temp1 - 0.5) / (temp2 * temp2);
    }
    temp1 = std::sin(std::sqrt(z[D - 1] * z[D - 1] + z[0] * z[0]));
    temp1 = temp1 * temp1;
    temp2 = 1 + 0.001 * (z[D - 1] * z[D - 1] + z[0] * z[0]);
    return f + 0.5 + (temp1 - 0.5) / (temp2 * temp2);
}

template <size_t cf, bool fs, bool fr> double cec17::escaffer6(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double temp1, temp2, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D - 1; i++) {
        temp1 = std::sin(std::sqrt(z[i] * z[i] + z[i + 1] * z[i + 1]));
        temp1 = temp1 * temp1;
        temp2 = 1 + 0.001 * (z[i] * z[i] + z[i + 1] * z[i + 1]);
        f += 0.5 + (temp1 - 0.5) / (temp2 * temp2);
    }
    temp1 = std::sin(std::sqrt(z[D - 1] * z[D - 1] + z[0] * z[0]));
    temp1 = temp1 * temp1;
    temp2 = 1 + 0.001 * (z[D - 1] * z[D - 1] + z[0] * z[0]);
    return f + 0.5 + (temp1 - 0.5) / (temp2 * temp2);
}

template <size_t cf, bool fs, bool fr>
double cec17::katsuura(const double x[], const size_t D) const {
    std::vector<double> z(D);
    const double tmp3 = std::pow(1 * D, 1.2);
    double tmp1;
    double f = 1;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0, D);
    for (size_t i = 0; i < D; i++) {
        double temp = 0;
        for (size_t j = 1; j <= 32; j++) {
            tmp1 = cec17util::fast_pow(2.0, j);
            const double tmp2 = tmp1 * z[i];
            temp += std::fabs(tmp2 - std::floor(tmp2 + 0.5)) / tmp1;
        }
        f *= std::pow(1.0 + static_cast<double>(i + 1) * temp, 10 / tmp3);
    }
    tmp1 = 10.0 / static_cast<double>(D * D);
    return f * tmp1 - tmp1;
}

template <size_t cf, bool fs, bool fr>
double cec17::grie_rosen(const double x[], const size_t D) const {
    std::vector<double> z(D);
    double temp, tmp1, tmp2, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0, D);
    z[0] += 1;
    for (size_t i = 0; i < D - 1; i++) {
        z[i + 1] += 1;
        tmp1 = z[i] * z[i] - z[i + 1];
        tmp2 = z[i] - 1;
        temp = 100 * tmp1 * tmp1 + tmp2 * tmp2;
        f += (temp * temp) / 4000 - std::cos(temp) + 1;
    }
    tmp1 = z[D - 1] * z[D - 1] - z[0];
    tmp2 = z[D - 1] - 1;
    temp = 100 * tmp1 * tmp1 + tmp2 * tmp2;
    return f + (temp * temp) / 4000 - std::cos(temp) + 1;
}

template <size_t cf, bool fs, bool fr>
double cec17::discus(const double x[], const size_t D) const {
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1, D);
    double f = 1e+06 * z[0] * z[0];
    for (size_t i = 1; i < D; i++)
        f += z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr> double cec17::discus(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    double f = 1e+06 * z[0] * z[0];
    for (size_t i = 1; i < D; i++)
        f += z[i] * z[i];
    return f;
}

template <size_t cf, bool fs, bool fr>
double cec17::weierstrass(const double x[], const size_t D) const {
    constexpr std::array<std::array<double, 2>, 21> data = cec17util::weierstrass_data();
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 0.5 / 100.0, D);
    for (size_t i = 0; i < D; i++) {
        double sum = 0;
        for (size_t j = 0; j <= 20; j++)
            sum += data[j][0] * std::cos(data[j][1] * (z[i] + 0.5));
        f += sum;
    }
    return f - static_cast<double>(D) * -1.99999904632568359375;
}

template <size_t cf, bool fs, bool fr> double cec17::griewank(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double s = 0, p = 1;
    shift_rotate<cf, fs, fr>(x, z.data(), 6);
    for (size_t i = 0; i < D; i++) {
        s += z[i] * z[i];
        p *= std::cos(z[i] / std::sqrt(1.0 + static_cast<double>(i)));
    }
    return 1 + s / 4000.0 - p;
}

template <size_t cf, bool fs, bool fr> double cec17::happycat(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double r2 = 0, sum = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0);
    for (size_t i = 0; i < D; i++) {
        z[i] = z[i] - 1;
        r2 += z[i] * z[i];
        sum += z[i];
    }
    return std::pow(std::fabs(r2 - static_cast<double>(D)), 2 / 8.0) +
           (0.5 * r2 + sum) / static_cast<double>(D) + 0.5;
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid1(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[3] = {size(0.2), size(0.4), get_D() - size(0.6)};
    const double *p[3] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return zakharov<cf, false, false>(p[0], s[0]) + rosenbrock<cf, false, false>(p[1], s[1]) +
           rastrigin<cf, false, false>(p[2], s[2]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid2(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[3] = {size(0.3), size(0.3), get_D() - size(0.6)};
    const double *p[3] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return ellipsoidal<cf, false, false>(p[0], s[0]) + schwefel<cf, false, false>(p[1], s[1]) +
           bent_cigar<cf, false, false>(p[2], s[2]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid3(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[3] = {size(0.3), size(0.3), D - size(0.6)};
    const double *p[3] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return bent_cigar<cf, false, false>(p[0], s[0]) + rosenbrock<cf, false, false>(p[1], s[1]) +
           bi_rastrigin<cf, false, false>(p[2], s[2]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid4(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[4] = {size(0.2), size(0.2), size(0.2), D - size(0.6)};
    const double *p[4] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return ellipsoidal<cf, false, false>(p[0], s[0]) + ackley<cf, false, false>(p[1], s[1]) +
           schaffer_F7<cf, false, false>(p[0], s[2]) + rastrigin<cf, false, false>(p[3], s[3]);
    // CEC implementation
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid5(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[4] = {size(0.2), size(0.2), size(0.3), D - size(0.7)};
    const double *p[4] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return bent_cigar<cf, false, false>(p[0], s[0]) + hgbat<cf, false, false>(p[1], s[1]) +
           rastrigin<cf, false, false>(p[2], s[2]) + rosenbrock<cf, false, false>(p[3], s[3]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid6(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[4] = {size(0.2), size(0.2), size(0.3), D - size(0.7)};
    const double *p[4] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return escaffer6<cf, false, false>(p[0], s[0]) + hgbat<cf, false, false>(p[1], s[1]) +
           rosenbrock<cf, false, false>(p[2], s[2]) + schwefel<cf, false, false>(p[3], s[3]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid7(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[5] = {size(0.1), size(0.2), size(0.2), size(0.2), D - size(0.7)};
    const double *p[5] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2], y.data() + s[0] + s[1] + s[2] + s[3]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return katsuura<cf, false, false>(p[0], s[0]) + ackley<cf, false, false>(p[1], s[1]) +
           grie_rosen<cf, false, false>(p[2], s[2]) + schwefel<cf, false, false>(p[3], s[3]) +
           rastrigin<cf, false, false>(p[4], s[4]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid8(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[5] = {size(0.2), size(0.2), size(0.2), size(0.2), D - size(0.8)};
    const double *p[5] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2], y.data() + s[0] + s[1] + s[2] + s[3]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return ellipsoidal<cf, false, false>(p[0], s[0]) + ackley<cf, false, false>(p[1], s[1]) +
           rastrigin<cf, false, false>(p[2], s[2]) + hgbat<cf, false, false>(p[3], s[3]) +
           discus<cf, false, false>(p[4], s[4]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid9(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[5] = {size(0.2), size(0.2), size(0.2), size(0.2), D - size(0.8)};
    const double *p[5] = {y.data(), y.data() + s[0], y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2], y.data() + s[0] + s[1] + s[2] + s[3]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return bent_cigar<cf, false, false>(p[0], s[0]) + rastrigin<cf, false, false>(p[1], s[1]) +
           grie_rosen<cf, false, false>(p[2], s[2]) + weierstrass<cf, false, false>(p[3], s[3]) +
           escaffer6<cf, false, false>(p[4], s[4]);
}

template <size_t cf, bool fs, bool fr> double cec17::hybrid10(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D), y(D);
    const size_t s[6] = {size(0.1), size(0.1), size(0.2), size(0.2), size(0.2), D - size(0.8)};
    const double *p[6] = {y.data(),
                          y.data() + s[0],
                          y.data() + s[0] + s[1],
                          y.data() + s[0] + s[1] + s[2],
                          y.data() + s[0] + s[1] + s[2] + s[3],
                          y.data() + s[0] + s[1] + s[2] + s[3] + s[4]};
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < D; i++)
        y[i] = z[shuffle_v[cf][i] - 1];
    return hgbat<cf, false, false>(p[0], s[0]) + katsuura<cf, false, false>(p[1], s[1]) +
           ackley<cf, false, false>(p[2], s[2]) + rastrigin<cf, false, false>(p[3], s[3]) +
           schwefel<cf, false, false>(p[4], s[4]) +
           schaffer_F7<cf, false, false>(p[0], s[5]); // CEC implementation
}

template <bool fr> double cec17::composite1(const double x[]) const {
    std::vector<double> fs = {rosenbrock<0, true, fr>(x), ellipsoidal<1, true, fr>(x) / 1e6,
                              rastrigin<2, true, fr>(x)};
    return composition(x, {10, 20, 30}, {0, 100, 200}, fs);
}

template <bool fr> double cec17::composite2(const double x[]) const {
    std::vector<double> fs = {rastrigin<0, true, fr>(x), griewank<1, true, fr>(x) * 10,
                              schwefel<2, true, fr>(x)};
    return composition(x, {10, 20, 30}, {0, 100, 200}, fs);
}

template <bool fr> double cec17::composite3(const double x[]) const {
    std::vector<double> fs = {rosenbrock<0, true, fr>(x), ackley<1, true, fr>(x) * 10,
                              schwefel<2, true, fr>(x), rastrigin<3, true, fr>(x)};
    return composition(x, {10, 20, 30, 40}, {0, 100, 200, 300}, fs);
}

template <bool fr> double cec17::composite4(const double x[]) const {
    std::vector<double> fs = {ackley<0, true, fr>(x) * 10, ellipsoidal<1, true, fr>(x) / 1e+6,
                              griewank<2, true, fr>(x) * 10, rastrigin<3, true, fr>(x)};
    return composition(x, {10, 20, 30, 40}, {0, 100, 200, 300}, fs);
}

template <bool fr> double cec17::composite5(const double x[]) const {
    std::vector<double> fs = {rastrigin<0, true, fr>(x) * 10, happycat<1, true, fr>(x),
                              ackley<2, true, fr>(x) * 10, discus<3, true, fr>(x) / 1e+6,
                              rosenbrock<4, true, fr>(x)};
    return composition(x, {10, 20, 30, 40, 50}, {0, 100, 200, 300, 400}, fs);
}

template <bool fr> double cec17::composite6(const double x[]) const {
    std::vector<double> fs = {escaffer6<0, true, fr>(x) / 2e+3, schwefel<1, true, fr>(x),
                              griewank<2, true, fr>(x) * 10, rosenbrock<3, true, fr>(x),
                              rastrigin<4, true, fr>(x) * 10};
    return composition(x, {10, 20, 20, 30, 40}, {0, 100, 200, 300, 400}, fs);
}

template <bool fr> double cec17::composite7(const double x[]) const {
    std::vector<double> fs = {
        hgbat<0, true, fr>(x) * 10,         rastrigin<1, true, fr>(x) * 10,
        schwefel<2, true, fr>(x) * 10 / 4,  bent_cigar<3, true, fr>(x) / 1e+26,
        ellipsoidal<4, true, fr>(x) / 1e+6, escaffer6<5, true, fr>(x) / 2e+3};
    return composition(x, {10, 20, 30, 40, 50, 60}, {0, 100, 200, 300, 400, 500}, fs);
}

template <bool fr> double cec17::composite8(const double x[]) const {
    std::vector<double> fs = {ackley<0, true, fr>(x) * 10,   griewank<1, true, fr>(x) * 10,
                              discus<2, true, fr>(x) / 1e+6, rosenbrock<3, true, fr>(x),
                              happycat<4, true, fr>(x),      escaffer6<5, true, fr>(x) / 2e+3};
    return composition(x, {10, 20, 30, 40, 50, 60}, {0, 100, 200, 300, 400, 500}, fs);
}

template <bool fr> double cec17::composite9(const double x[]) const {
    std::vector<double> fs = {hybrid5<0, true, fr>(x), hybrid6<1, true, fr>(x),
                              hybrid7<2, true, fr>(x)};
    return composition(x, {10, 30, 50}, {0, 100, 200}, fs);
}

template <bool fr> double cec17::composite10(const double x[]) const {
    std::vector<double> fs = {hybrid5<0, true, fr>(x), hybrid8<1, true, fr>(x),
                              hybrid9<2, true, fr>(x)};
    return composition(x, {10, 30, 50}, {0, 100, 200}, fs);
}

bool cec17::test() const {
    bool passed = true;
    constexpr size_t num_fun = 30, Np = 11;
    const std::vector vec_D = {10, 30, 50, 100};
    const std::string name = dir + "/cec17/test.txt";
    std::ifstream file(name);
    if (!file.is_open())
        throw std::runtime_error("Cannot open input file: " + name);
    std::vector<std::vector<std::vector<double>>> t_fv;
    for (size_t f = 0; f < num_fun; f++) {
        std::vector<std::vector<double>> d_sol;
        for (size_t d = 0; d < vec_D.size(); d++) {
            std::vector<double> sol;
            for (size_t v = 0; v < Np; v++) {
                double value;
                file >> value;
                sol.push_back(value);
            }
            d_sol.push_back(sol);
        }
        t_fv.push_back(d_sol);
    }
    file.close();
    const auto prob = clone();
    for (size_t f = 1; f <= num_fun; f++) {
        for (size_t idx_D = 0; idx_D < vec_D.size(); idx_D++) {
            constexpr size_t num_threads = 1, tid = 0;
            const size_t D = vec_D[idx_D];
            (dynamic_cast<cec17 *>(prob.get()))->set_fun(f);
            prob->set_D(D);
            prob->init();
            std::vector<std::vector<double>> opt =
                (dynamic_cast<cec17 *>(prob.get()))->get_oshift();
            core::rpsobc::population pop1;
            pop1.init(Np, D, Np, num_threads);
            pop1.load(0, opt[0], t_fv[f - 1][idx_D][0]);
            for (size_t v = 1; v < Np; v++)
                pop1.load(v, std::vector(D, (v - 1) * 10.0), t_fv[f - 1][idx_D][v]);
            core::rpsobc::population pop2(pop1);
            core::rpsobc::evaluator::cpu cpu(dynamic_cast<problem &>(*prob), num_threads, Np);
            pop2.invalidate_fitness();
            cpu.async_evaluate(pop2, 0, pop2.size(), tid);
            cpu.wait_for_evaluation(tid);
            if (!pop1.app_equal(pop2)) {
                std::cerr << get_name() + " F" + std::to_string(f) << "(" << D << ")"
                          << " CPU FAILED" << std::endl;
                passed = false;
            }
#ifdef SSCE_CUDA_VERSION
            for (auto mode = gpu_mode_t::thread; mode <= gpu_mode_t::block;
                 mode = static_cast<gpu_mode_t>(static_cast<int>(mode) + 1)) {
                prob->set_gpu_mode(mode);
                core::rpsobc::evaluator::cuda cuda(dynamic_cast<problem &>(*prob), num_threads, Np,
                                                   {0});
                pop2.invalidate_fitness();
                cuda.async_evaluate(pop2, 0, pop2.size(), tid);
                cuda.wait_for_evaluation(tid);
                if (!pop1.app_equal(pop2)) {
                    std::cerr << get_name() + " F" + std::to_string(f) << " CUDA "
                              << gpu_mode_to_string(mode) << " FAILED" << std::endl;
                    passed = false;
                }
            }
#endif
        }
    }
    return passed;
}
} // namespace ssce::rpsobc::problem
