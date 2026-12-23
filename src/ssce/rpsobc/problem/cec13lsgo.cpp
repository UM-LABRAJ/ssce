/**
 * @file        cec13lsgo.cpp
 * @author      Original: Daniel Molina; Modifications: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2013–2016; Modifications: 2026

 * @note        Based on code from "cec2013lsgo" by Daniel Molina
 *              Original source: https://github.com/dmolina/cec2013lsgo
 *              License: GPL-3.0-only (see original LICENSE)
 *
 * @copyright   Original (c) 2013–2016 Daniel Molina;
 *              Modifications (c) 2026 Borko Bošković (borko.boskovic@um.si)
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

#include "cec13lsgo.hpp"
#include "data_dir.hpp"
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <numbers>
#include <sstream>

#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
cec13lsgo::cec13lsgo()
    : problem("CEC13LSGO", "CEC Large Scale Global Optimization"), fun(1),
      dir(default_data_dir()) {
    set_D(1000);
    parameters();
}

cec13lsgo::cec13lsgo(const cec13lsgo &cec) : problem(cec), fun(cec.fun), dir(cec.dir) {
    parameters();
}

void cec13lsgo::parameters() {
    interface::add_info("Tech. rep. 2013",
                        std::string("X. Li, K. Tang, M. Omidvar, Z. Yang and K. Qin,") +
                            "Benchmark Functions for the CEC'2013 Special Session and Competition" +
                            "on Large Scale Global Optimization, Technical Report," +
                            "Evolutionary Computation and Machine Learning Group, " +
                            "RMIT University, Australia, 2013");
    interface::add_info("Reference implementation", "https://github.com/dmolina/cec2013lsgo.git");
}

void cec13lsgo::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    add_option(options, "fun", "Function number", fun, "1");
    add_option(options, "dir", "Directory of data", dir, default_data_dir());
}

void cec13lsgo::load_optimum() {
    optimum.resize(get_D());
    std::string filename = dir + "/cec13lsgo/F" + std::to_string(fun) + "-xopt.txt";
    if (std::ifstream file(filename); file.is_open()) {
        size_t c = 0;
        std::string line;
        std::string value;
        std::stringstream iss;
        while (std::getline(file, line)) {
            iss << line;
            while (std::getline(iss, value, ',') && c < get_D())
                optimum[c++] = std::stod(value);
            iss.clear();
        }
        file.close();
    } else
        throw std::runtime_error("Cannot open file: " + filename);
}

void cec13lsgo::load_permutation() {
    permutation.resize(get_D());
    const std::string filename = dir + "/cec13lsgo/F" + std::to_string(fun) + "-p.txt";
    if (std::ifstream file(filename); file.is_open()) {
        int c = 0;
        std::string value;
        while (std::getline(file, value, ','))
            permutation[c++] = std::stoi(value) - 1;
    } else
        throw std::runtime_error("Cannot open file: " + filename);
}

void cec13lsgo::load_R(const std::vector<size_t> &v) {
    std::vector<std::vector<double>> *p = nullptr;
    for (size_t dim : v) {
        switch (dim) {
        case 25: {
            r25 = std::vector(dim, std::vector<double>(dim));
            p = &r25;
            break;
        }
        case 50: {
            r50 = std::vector(dim, std::vector<double>(dim));
            p = &r50;
            break;
        }
        case 100: {
            r100 = std::vector(dim, std::vector<double>(dim));
            p = &r100;
            break;
        }
        default: {
            throw std::runtime_error("Dimension for loading rotating matrix R not supported: )" +
                                     std::to_string(dim));
        }
        }
        std::string filename =
            dir + "/cec13lsgo/F" + std::to_string(fun) + "-R" + std::to_string(dim) + ".txt";
        if (std::ifstream file(filename); file.is_open()) {
            size_t i = 0;
            std::string line;
            std::string value;
            std::stringstream iss;
            while (std::getline(file, line)) {
                size_t j = 0;
                iss << line;
                while (std::getline(iss, value, ',')) {
                    (*p)[i][j] = std::stod(value);
                    j++;
                }
                iss.clear();
                i++;
            }
            file.close();
        } else
            throw std::runtime_error("Cannot open file: " + filename);
    }
}

void cec13lsgo::load_S() {
    s.resize(s_size);
    const std::string filename = dir + "/cec13lsgo/F" + std::to_string(fun) + "-s.txt";
    if (std::ifstream file(filename); file.is_open()) {
        std::string value;
        int c = 0;
        while (std::getline(file, value))
            s[c++] = std::stoi(value);
    } else
        throw std::runtime_error("Cannot open file: " + filename);
}

void cec13lsgo::load_W() {
    w.resize(s_size);
    const std::string filename = dir + "/cec13lsgo/F" + std::to_string(fun) + "-w.txt";
    if (std::ifstream file(filename); file.is_open()) {
        std::string value;
        int c = 0;
        while (std::getline(file, value))
            w[c++] = stod(value);
    } else
        throw std::runtime_error("Cannot open file: " + filename);
}

void cec13lsgo::load_ovector_vec() {
    ovector_vec = std::vector<std::vector<double>>(s_size);
    std::string filename = dir + "/cec13lsgo/F" + std::to_string(fun) + "-xopt.txt";
    if (std::ifstream file(filename); file.is_open()) {
        std::string line;
        std::string value;
        int up = 0;
        int i = -1;
        int c = 0;
        std::stringstream iss;
        while (std::getline(file, line)) {
            if (c == up) {
                i++;
                ovector_vec[i] = std::vector<double>(s[i]);
                up += s[i];
            }
            iss << line;
            while (std::getline(iss, value, ',')) {
                ovector_vec[i][c - (up - s[i])] = std::stod(value);
                c++;
            }
            iss.clear();
        }
        file.close();
    } else
        throw std::runtime_error("Cannot open file: " + filename);
}

void cec13lsgo::init() {
    problem::init();
    switch (fun) {
    case 1: {
        set_D(1000);
        load_optimum();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f1;
        break;
    }
    case 2: {
        set_D(1000);
        load_optimum();
        set_min(std::vector<double>(get_D(), -5));
        set_max(std::vector<double>(get_D(), 5));
        evaluate_ptr = &cec13lsgo::f2;
        break;
    }
    case 3: {
        set_D(1000);
        load_optimum();
        set_min(std::vector<double>(get_D(), -32));
        set_max(std::vector<double>(get_D(), 32));
        evaluate_ptr = &cec13lsgo::f3;
        break;
    }
    case 4: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 7;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f4;
        break;
    }
    case 5: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 7;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -5));
        set_max(std::vector<double>(get_D(), 5));
        evaluate_ptr = &cec13lsgo::f5;
        break;
    }
    case 6: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 7;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -32));
        set_max(std::vector<double>(get_D(), 32));
        evaluate_ptr = &cec13lsgo::f6;
        break;
    }
    case 7: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 7;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f7;
        break;
    }
    case 8: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 20;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f8;
        break;
    }
    case 9: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 20;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f9;
        break;
    }
    case 10: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 20;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -5));
        set_max(std::vector<double>(get_D(), 5));
        evaluate_ptr = &cec13lsgo::f10;
        break;
    }
    case 11: {
        set_D(1000);
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 20;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -32));
        set_max(std::vector<double>(get_D(), 32));
        evaluate_ptr = &cec13lsgo::f11;
        break;
    }
    case 12: {
        set_D(1000);
        load_optimum();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f12;
        break;
    }
    case 13: {
        set_D(905);
        overlap = 5;
        load_optimum();
        load_permutation();
        load_R({25, 50, 100});
        s_size = 20;
        load_S();
        load_W();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f13;
        break;
    }
    case 14: {
        set_D(905);
        overlap = 5;
        s_size = 20;
        load_permutation();
        load_R({25, 50, 100});
        load_S();
        load_W();
        load_optimum();
        load_ovector_vec();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f14;
        break;
    }
    case 15: {
        set_D(1000);
        load_optimum();
        set_min(std::vector<double>(get_D(), -100));
        set_max(std::vector<double>(get_D(), 100));
        evaluate_ptr = &cec13lsgo::f15;
        break;
    }
    default: {
        throw std::runtime_error("CEC'13 LSGO function number: " + std::to_string(fun) +
                                 " not supported.");
    }
    }
    set_bkt_fitness(0);
    core::problem::init();
}

void cec13lsgo::benchmark(const std::shared_ptr<core::algorithm> alg,
                          std::vector<run_t> &to_do) const {
    for (size_t f = 1; f <= 15; f++) {
        for (size_t run = 1; run <= 25; run++) {
            auto a = alg->clone();
            std::unique_ptr<cec13lsgo> p(dynamic_cast<cec13lsgo *>(this->clone().release()));
            p->set_fun(f);
            p->set_precision(16);
            a->set_nfes_lmt(3000000);
            a->set_log_level(1);
            a->set_bkt(true);
            p->set_epsilon(1e-8);
            a->set_precision(16);
            a->set_sampling_nfes(
                {static_cast<size_t>(1.2e+5), static_cast<size_t>(6.0e+5), 3000000});
            a->set_seed(run);

            to_do.emplace_back(
                run_t{run, std::move(p), std::move(a), "fun" + std::to_string(f), {{"fun", f}}});
        }
    }
}

double cec13lsgo::cpu_evaluate(const double x[]) const { return (this->*evaluate_ptr)(x); }

inline void cec13lsgo::transform_osz(std::vector<double> &x) {
    for (double &i : x) {
        const double h = hat(i);
        i = sign(i) * std::exp(h + 0.049 * (std::sin(c1(i) * h) + std::sin(c2(i) * h)));
    }
}

inline void cec13lsgo::transform_asy(std::vector<double> &x, const double beta) {
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] > 0)
            x[i] = std::pow(x[i], 1 + beta * static_cast<double>(i) /
                                          static_cast<double>(x.size() - 1) * std::sqrt(x[i]));
    }
}

inline void cec13lsgo::lambda(std::vector<double> &x, const double alpha) {
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = x[i] *
               std::pow(alpha, 0.5 * static_cast<double>(i) / static_cast<double>(x.size() - 1));
}

inline void cec13lsgo::multiply(const std::vector<double> &v,
                                const std::vector<std::vector<double>> &m, std::vector<double> &r) {
    for (size_t i = 0; i < v.size(); i++) {
        r[i] = 0;
        for (size_t j = 0; j < v.size(); j++)
            r[i] += v[j] * m[i][j];
    }
}

inline void cec13lsgo::rotate_vector(const size_t i, size_t &c, const std::vector<double> &x,
                                     std::vector<double> &r) const {
    std::vector<double> z(s[i]);
    r.resize(s[i]);
    for (size_t j = c; j < c + s[i]; ++j)
        z[j - c] = x[permutation[j]];
    if (s[i] == 25) {
        multiply(z, r25, r);
    } else if (s[i] == 50) {
        multiply(z, r50, r);
    } else if (s[i] == 100) {
        multiply(z, r100, r);
    } else {
        throw std::out_of_range("size of rotation matrix out of range");
    }
    c = c + s[i];
}

inline void cec13lsgo::rotate_vector_conform(const size_t i, size_t &c,
                                             const std::vector<double> &x,
                                             std::vector<double> &r) const {
    std::vector<double> z(s[i]);
    r.resize(s[i]);
    const size_t start = c - i * overlap;
    for (size_t j = start; j < start + s[i]; ++j)
        z[j - start] = x[permutation[j]];
    if (s[i] == 25) {
        multiply(z, r25, r);
    } else if (s[i] == 50) {
        multiply(z, r50, r);
    } else if (s[i] == 100) {
        multiply(z, r100, r);
    } else {
        throw std::out_of_range("size of rotation matrix out of range");
    }
    c = c + s[i];
}

inline void cec13lsgo::rotate_vector_conflict(const size_t i, size_t &c,
                                              const std::vector<double> &x,
                                              std::vector<double> &r) const {
    std::vector<double> z(s[i]);
    r.resize(s[i]);
    const size_t start = c - i * overlap;
    for (size_t j = start; j < start + s[i]; ++j)
        z[j - start] = x[permutation[j]] - ovector_vec[i][j - start];
    if (s[i] == 25) {
        multiply(z, r25, r);
    } else if (s[i] == 50) {
        multiply(z, r50, r);
    } else if (s[i] == 100) {
        multiply(z, r100, r);
    } else {
        throw std::out_of_range("size of rotation matrix out of range");
    }
    c = c + s[i];
}

inline double cec13lsgo::elliptic(std::vector<double> &x) {
    double result = 0;
    transform_osz(x);
    for (size_t i = 0; i < x.size(); i++)
        result += std::pow(1.0e6, static_cast<double>(i) / static_cast<double>(x.size() - 1)) *
                  x[i] * x[i];
    return result;
}

inline double cec13lsgo::rastrigin(std::vector<double> &x) {
    transform_osz(x);
    transform_asy(x, 0.2);
    lambda(x, 10);
    double sum = 0;
    for (const double i : x)
        sum += i * i - 10 * std::cos(2 * std::numbers::pi * i) + 10;
    return sum;
}

inline double cec13lsgo::ackley(std::vector<double> &x) {
    double sum1 = 0, sum2 = 0;
    transform_osz(x);
    transform_asy(x, 0.2);
    lambda(x, 10);
    for (const double i : x) {
        sum1 += (i * i);
        sum2 += std::cos(2.0 * std::numbers::pi * i);
    }
    return -20.0 * std::exp(-0.2 * std::sqrt(sum1 / static_cast<double>(x.size()))) -
           std::exp(sum2 / static_cast<double>(x.size())) + 20.0 + std::numbers::e;
}

inline double cec13lsgo::schwefel(std::vector<double> &x) {
    double s1 = 0, s2 = 0;
    transform_osz(x);
    transform_asy(x, 0.2);
    for (const double j : x) {
        s1 += j;
        s2 += (s1 * s1);
    }
    return s2;
}

inline double cec13lsgo::sphere(const std::vector<double> &x) {
    double sum = 0;
    for (const double i : x)
        sum += i * i;
    return sum;
}

inline double cec13lsgo::rosenbrock(const std::vector<double> &x) {
    double r = 0;
    for (size_t j = 0; j < x.size() - 1; j++) {
        double t = ((x[j] * x[j]) - x[j + 1]);
        r += (100.0 * t * t);
        t = (x[j] - 1.0);
        r += (t * t);
    }
    return r;
}

double cec13lsgo::f1(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    return elliptic(y);
}

double cec13lsgo::f2(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    return rastrigin(y);
}

double cec13lsgo::f3(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    return ackley(y);
}

double cec13lsgo::f4(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    size_t c = 0;
    double result = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * elliptic(r);
    }
    std::vector<double> z(D - c);
    for (size_t i = c; i < D; i++)
        z[i - c] = y[permutation[i]];
    return result + elliptic(z);
}

double cec13lsgo::f5(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    size_t c = 0;
    double result = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * rastrigin(r);
    }
    std::vector<double> z(D - c);
    for (size_t i = c; i < D; i++)
        z[i - c] = y[permutation[i]];
    return result + rastrigin(z);
}

double cec13lsgo::f6(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * ackley(r);
    }
    std::vector<double> z(D - c);
    for (size_t i = c; i < D; i++)
        z[i - c] = y[permutation[i]];
    return result + ackley(z);
}

double cec13lsgo::f7(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * schwefel(r);
    }
    std::vector<double> z(D - c);
    for (size_t i = c; i < D; i++)
        z[i - c] = y[permutation[i]];
    return result + sphere(z);
}

double cec13lsgo::f8(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * elliptic(r);
    }
    return result;
}

double cec13lsgo::f9(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * rastrigin(r);
    }
    return result;
}

double cec13lsgo::f10(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * ackley(r);
    }
    return result;
}

double cec13lsgo::f11(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector(i, c, y, r);
        result += w[i] * schwefel(r);
    }
    return result;
}

double cec13lsgo::f12(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    return rosenbrock(y);
}

double cec13lsgo::f13(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector_conform(i, c, y, r);
        result += w[i] * schwefel(r);
    }
    return result;
}

double cec13lsgo::f14(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> r, y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j];
    double result = 0;
    size_t c = 0;
    for (size_t i = 0; i < s_size; i++) {
        rotate_vector_conflict(i, c, y, r);
        result += w[i] * schwefel(r);
    }
    return result;
}

double cec13lsgo::f15(const double x[]) const {
    const size_t D = get_D();
    std::vector<double> y(D);
    for (size_t j = 0; j < D; j++)
        y[j] = x[j] - optimum[j];
    return schwefel(y);
}

bool cec13lsgo::test() const {
    bool passed = true;
    constexpr size_t num_fun = 15, Np = 6;
    const std::string name = dir + "/cec13lsgo/test.txt";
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
        (dynamic_cast<cec13lsgo *>(prob.get()))->set_fun(f);
        prob->init();
        const size_t D = prob->get_D();
        std::vector<double> opt = (dynamic_cast<cec13lsgo *>(prob.get()))->get_optimum();
        core::rpsobc::population pop1;
        pop1.init(Np, D, Np, num_threads);
#ifdef NDEBUG
        if (f == 10)
            pop1.load(0, opt, 0);
#else
        if (f == 10)
            pop1.load(0, opt, 2.01047792178125e-09);
#endif
        else
            pop1.load(0, opt, t_fv[f - 1][0]);
        for (size_t v = 1; v < Np; v++)
            pop1.load(v, std::vector(D, 5.0 / v), t_fv[f - 1][v]);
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
        if (f == 10)
            pop1.load(0, opt, t_fv[f - 1][0]);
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
