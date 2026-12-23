/**
 * @file        cec19.cpp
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

#include "cec19.hpp"
#include "data_dir.hpp"
#include "ssce/core/rpsobc/algorithm.hpp"

#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
cec19::cec19()
    : problem("CEC19", "CEC Single Objective Bound Constrained Numerical Optimization"), fun(1),
      dir(default_data_dir()) {
    add_info();
}

cec19::cec19(const cec19 &cec) : problem(cec), fun(cec.fun), dir(cec.dir) { add_info(); }

void cec19::add_info() {
    interface::add_info(
        "Tech. rep. 2019",
        std::string("Price, K. V., et al. Problem definitions and evaluation criteria for ") +
            "the 100-digit challenge special session and competition on single objective " +
            "numerical optimization. Technical report. Singapore: Nanyang Technological " +
            "University, 2018.");
    interface::add_info("Reference implementation", "https://github.com/P-N-Suganthan/CEC2019.git");
}

void cec19::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    add_option(options, "fun", "Function number", fun, "1");
    add_option(options, "dir", "Directory of data", dir, default_data_dir());
}

double cec19::cpu_evaluate(const double x[]) const {
    return (this->*evaluate_ptr)(x) + get_bkt_fitness();
}

void cec19::load_matrix() {
    if (fun > 3 && fun <= 10) {
        const std::string name =
            dir + "/cec19/M_" + std::to_string(fun) + "_D" + std::to_string(get_D()) + ".txt";
        std::ifstream file(name);
        if (!file.is_open())
            throw std::runtime_error("Cannot open input file: " + name);
        rotate_m = std::vector(1, std::vector(get_D(), std::vector<double>(get_D())));
        for (size_t i = 0; i < get_D(); i++) {
            for (size_t j = 0; j < get_D(); j++) {
                file >> rotate_m[0][i][j];
            }
        }
        file.close();
    }
}

void cec19::load_shift() {
    if (fun > 3 && fun <= 10) {
        const std::string name = dir + "/cec19/shift_data_" + std::to_string(fun) + ".txt";
        std::ifstream file(name);
        if (!file.is_open())
            throw std::runtime_error("Cannot open input file: " + name);
        oshift = std::vector(1, std::vector<double>(get_D()));
        for (size_t i = 0; i < get_D(); i++)
            file >> oshift[0][i];
        file.close();
    }
}

void cec19::init() {
    set_bkt_fitness(1);
    switch (fun) {
    case (1): {
        evaluate_ptr = &cec19::chebyshev;
        set_D(9);
        set_min(std::vector<double>(get_D(), -8192));
        set_max(std::vector<double>(get_D(), 8192));
        double a = 1, b = 1.2;
        chebyshev_v = 0;
        for (size_t j = 0; j < get_D() - 2; j++) {
            chebyshev_v = 2.4 * b - a;
            a = b;
            b = chebyshev_v;
        }
        break;
    }
    case (2): {
        evaluate_ptr = &cec19::hilbert;
        set_D(16);
        set_min(std::vector<double>(get_D(), -16384));
        set_max(std::vector<double>(get_D(), 16384));
        const auto b = static_cast<size_t>(std::sqrt(get_D()));
        for (size_t i = 0; i < b; i++) {
            for (size_t j = 0; j < b; j++)
                hilbert_v[i][j] = 1.0 / static_cast<double>(i + j + 1);
        }
        break;
    }
    case (3): {
        evaluate_ptr = &cec19::lennard_jones;
        set_D(18);
        set_min(std::vector<double>(get_D(), -4));
        set_max(std::vector<double>(get_D(), 4));
        break;
    }
    case (4): {
        evaluate_ptr = &cec19::rastrigin<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (5): {
        evaluate_ptr = &cec19::griewank<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (6): {
        evaluate_ptr = &cec19::weierstrass<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (7): {
        evaluate_ptr = &cec19::schwefel<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (8): {
        evaluate_ptr = &cec19::escaffer6<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (9): {
        evaluate_ptr = &cec19::happycat<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    case (10): {
        evaluate_ptr = &cec19::ackley<0, true, true>;
        set_D(10);
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        break;
    }
    default: {
        throw std::runtime_error("CEC'19 function number: " + std::to_string(fun));
    }
    }

    load_matrix();
    load_shift();
    problem::init();
}

void cec19::benchmark(std::shared_ptr<ssce::core::algorithm> alg, std::vector<run_t> &to_do) const {
    for (size_t f = 1; f <= 10; f++) {
        for (size_t run = 1; run <= 50; run++) {
            std::unique_ptr<core::rpsobc::algorithm> a(
                dynamic_cast<core::rpsobc::algorithm *>(alg->clone().release()));
            std::unique_ptr<cec19> p(dynamic_cast<cec19 *>(this->clone().release()));
            p->set_fun(f);
            p->set_epsilon(0.000000001);
            a->set_log_level(1);
            a->set_bkt(true);
            a->set_sampling_fit(
                {2, 1.1, 1.01, 1.001, 1.0001, 1.00001, 1.000001, 1.0000001, 1.00000001});
            a->set_precision(16);
            a->set_seed(run);
            to_do.emplace_back(run_t{run,
                                     std::move(p),
                                     std::move(a),
                                     "fun" + std::to_string(f),
                                     {{"fun", f}}});
        }
    }
}

template <size_t cf> void cec19::shift(const double x[], double z[]) const {
    for (size_t i = 0; i < get_D(); i++)
        z[i] = x[i] - oshift[cf][i];
}

template <size_t cf> void cec19::rotate(const double x[], double z[]) const {
    for (size_t i = 0; i < get_D(); i++) {
        z[i] = 0;
        for (size_t j = 0; j < get_D(); j++)
            z[i] += x[j] * rotate_m[cf][i][j];
    }
}

template <size_t cf, bool fs, bool fr>
void cec19::shift_rotate(const double x[], double z[], const double shift_rate) const {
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

double cec19::chebyshev(const double x[]) const {
    const size_t D = get_D();
    const size_t sample = 32 * D;
    double px, y = -1, sum = 0;
    const double dy = 2. / static_cast<double>(sample);
    for (size_t i = 0; i <= sample; i++) {
        px = x[0];
        for (size_t j = 1; j < D; j++) {
            px = y * px + x[j];
        }
        if (px < -1 || px > 1) {
            sum += (1. - std::abs(px)) * (1. - std::abs(px));
        }
        y += dy;
    }
    for (size_t i = 0; i < 2; i++) {
        px = x[0];
        for (size_t j = 1; j < D; j++)
            px = 1.2 * px + x[j];
        if (px < chebyshev_v) {
            sum += px * px;
        }
    }
    return sum;
}

double cec19::hilbert(const double x[]) const {
    double sum = 0;
    double y[10][10];
    const auto b = static_cast<size_t>(std::sqrt(get_D()));
    for (size_t j = 0; j < b; j++) {
        for (size_t k = 0; k < b; k++) {
            y[j][k] = 0;
            for (size_t i = 0; i < b; i++)
                y[j][k] += hilbert_v[j][i] * x[k + b * i];
        }
    }
    for (size_t i = 0; i < b; i++) {
        for (size_t j = 0; j < b; j++) {
            if (i == j)
                sum += std::fabs(y[i][j] - 1);
            else
                sum += std::fabs(y[i][j]);
        }
    }
    return sum;
}

double cec19::lennard_jones(const double x[]) const {
    double sum = 0;
    const size_t k = get_D() / 3;
    for (size_t i = 0; i < k - 1; i++) {
        for (size_t j = i + 1; j < k; j++) {
            const size_t a = 3 * i;
            const size_t b = 3 * j;
            const double xd = x[a] - x[b];
            const double yd = x[a + 1] - x[b + 1];
            const double zd = x[a + 2] - x[b + 2];
            const double ed = xd * xd + yd * yd + zd * zd;
            if (const double ud = ed * ed * ed; ud > 1.0e-10)
                sum += (1.0 / ud - 2.0) / ud;
            else
                sum += 1.0e20;
        }
    }
    return sum + 12.7120622568;
}

template <size_t cf, bool fs, bool fr> double cec19::rastrigin(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5.12 / 100);
    for (size_t i = 0; i < get_D(); i++)
        f += z[i] * z[i] - 10 * std::cos(2.0 * std::numbers::pi * z[i]);
    return f + static_cast<double>(D) * 10;
}

template <size_t cf, bool fs, bool fr> double cec19::griewank(const double x[]) const {
    std::vector<double> z(get_D());
    double s = 0, p = 1;
    shift_rotate<cf, fs, fr>(x, z.data(), 6);
    for (size_t i = 0; i < get_D(); i++) {
        s += z[i] * z[i];
        p *= std::cos(z[i] / std::sqrt(1.0 + static_cast<double>(i)));
    }
    return 1 + s / 4000 - p;
}

template <size_t cf, bool fs, bool fr> double cec19::weierstrass(const double x[]) const {
    constexpr std::array<std::array<double, 2>, 21> data = cec19util::weierstrass_data();
    const size_t D = get_D();
    std::vector<double> z(D);
    shift_rotate<cf, fs, fr>(x, z.data(), 0.5 / 100.0);
    double f = 0;
    for (size_t i = 0; i < D; i++) {
        double sum = 0;
        for (size_t j = 0; j <= 20; j++)
            sum += data[j][0] * std::cos(data[j][1] * (z[i] + 0.5));
        f += sum;
    }
    return f - static_cast<double>(D) * -1.99999904632568359375;
}

template <size_t cf, bool fs, bool fr> double cec19::schwefel(const double x[]) const {
    std::vector<double> z(get_D());
    const size_t D = get_D();
    double tmp, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 10);
    for (size_t i = 0; i < get_D(); i++) {
        z[i] += 4.209687462275036e+002;
        if (z[i] > 500) {
            f -= (500.0 - std::fmod(z[i], 500)) * std::sin(std::sqrt(500.0 - std::fmod(z[i], 500)));
            tmp = (z[i] - 500.0) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else if (z[i] < -500) {
            f -= (-500.0 + std::fmod(std::fabs(z[i]), 500)) *
                 std::sin(std::sqrt(500.0 - std::fmod(std::fabs(z[i]), 500)));
            tmp = (z[i] + 500) / 100;
            f += tmp * tmp / static_cast<double>(D);
        } else
            f -= z[i] * std::sin(std::sqrt(std::fabs(z[i])));
    }
    return f + 4.189828872724338e+2 * static_cast<double>(D);
}

template <size_t cf, bool fs, bool fr> double cec19::escaffer6(const double x[]) const {
    std::vector<double> z(get_D());
    double temp1, temp2, f = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 1);
    for (size_t i = 0; i < get_D() - 1; i++) {
        temp1 = std::sin(std::sqrt(z[i] * z[i] + z[i + 1] * z[i + 1]));
        temp1 = temp1 * temp1;
        temp2 = 1 + 0.001 * (z[i] * z[i] + z[i + 1] * z[i + 1]);
        f += 0.5 + (temp1 - 0.5) / (temp2 * temp2);
    }
    temp1 = std::sin(std::sqrt(z[get_D() - 1] * z[get_D() - 1] + z[0] * z[0]));
    temp1 = temp1 * temp1;
    temp2 = 1 + 0.001 * (z[get_D() - 1] * z[get_D() - 1] + z[0] * z[0]);
    return f + 0.5 + (temp1 - 0.5) / (temp2 * temp2);
}

template <size_t cf, bool fs, bool fr> double cec19::happycat(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> z(D);
    double r2 = 0, sum = 0;
    shift_rotate<cf, fs, fr>(x, z.data(), 5 / 100.0);
    for (size_t i = 0; i < D; i++) {
        z[i] = z[i] - 1;
        r2 += z[i] * z[i];
        sum += z[i];
    }
    return std::pow(std::abs(r2 - static_cast<double>(D)), 2 / 8.0) +
           (0.5 * r2 + sum) / static_cast<double>(D) + 0.5;
}

template <size_t cf, bool fs, bool fr> double cec19::ackley(const double x[]) const {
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

bool cec19::test() const {
    bool passed = true;
    constexpr size_t num_fun = 10, Np = 5;
    const std::string name = dir + "/cec19/test.txt";
    std::ifstream file(name);
    if (!file.is_open())
        throw std::runtime_error("Cannot open input file: " + name);
    std::vector<std::vector<double>> t_fv;
    for (size_t f = 0; f < num_fun; f++) {
        std::vector<double> sol;
        double value;
        for (size_t v = 0; v < Np; v++) {
            file >> value;
            sol.push_back(value);
        }
        t_fv.push_back(sol);
    }
    file.close();
    const auto prob = clone();
    for (size_t f = 1; f <= num_fun; f++) {
        constexpr size_t num_threads = 1, tid = 0;
        (dynamic_cast<cec19 *>(prob.get()))->set_fun(f);
        prob->init();
        const size_t D = prob->get_D();
        std::vector<std::vector<double>> opt = (dynamic_cast<cec19 *>(prob.get()))->get_oshift();
        if (f == 3) {
            opt = std::vector(1, std::vector<double>(D));
            opt[0] = {-1.1269090271508997, -2.134945031354273,  3.0298151513676754,
                      -1.8561445647668091, -2.7354163368539632, 3.344025419054732,
                      -1.348228253775565,  -2.1841952281385075, 3.999189068295755,
                      -1.5679771668002962, -1.3640105675602923, 3.479486200324747,
                      -2.075896863231536,  -1.9152323437021723, 2.824317222438919,
                      -2.297219025886818,  -1.9644759838299575, 3.793683700693};
        } else if (f < 3)
            opt = std::vector(1, std::vector(D, 0.0));

        core::rpsobc::population pop1;
        pop1.init(Np, D, Np, num_threads);
        pop1.load(0, opt[0], t_fv[f - 1][0]);
        for (size_t v = 1; v < 5; v++)
            pop1.load(v, std::vector(D, (v - 1) / 4.0), t_fv[f - 1][v]);
        core::rpsobc::population pop2(pop1);

        core::rpsobc::evaluator::cpu cpu(dynamic_cast<problem &>(*prob), num_threads, Np);
        pop2.invalidate_fitness();
        cpu.async_evaluate(pop2, 0, pop2.size(), tid);
        cpu.wait_for_evaluation(tid);
        if (!pop1.app_equal(pop2)) {
            std::cerr << get_name() + " F" + std::to_string(f) << " CPU FAILED" << std::endl;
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
    return passed;
}
} // namespace ssce::rpsobc::problem
