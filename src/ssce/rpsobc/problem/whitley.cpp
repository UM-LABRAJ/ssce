/**
 * @file        whitley.cpp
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

#include "whitley.hpp"
#include <cmath>

#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
void whitley::init() {
    core::problem::init();
    set_bkt_fitness(0);
    set_min(std::vector(get_D(), -10.24));
    set_max(std::vector(get_D(), 10.24));
}

void whitley::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    register_D(options, "10");
}

void whitley::benchmark(const std::shared_ptr<core::algorithm> alg,
                        std::vector<run_t> &to_do) const {
    for (size_t d = 10; d <= 100; d += 10) {
        for (size_t run = 1; run <= 100; run++) {
            auto a = alg->clone();
            auto p = this->clone();
            a->set_bkt();
            a->set_nfes_lmt(10000000);
            p->set_D(d);
            to_do.emplace_back(run_t{run, std::move(p), std::move(a), "D" + std::to_string(d), {}});
        }
    }
}

double whitley::cpu_evaluate(const double x[]) const {
    const size_t D = get_D();
    double sum = 0.0;
    for (size_t i = 0; i < D; ++i) {
        const double xi2 = x[i] * x[i];
        for (size_t j = 0; j < D; ++j) {
            const double a = xi2 - x[j];
            const double b = 1.0 - x[j];
            const double y = 100.0 * a * a + b * b;
            sum += y * y / 4000.0 - std::cos(y) + 1.0;
        }
    }
    return sum;
}

bool whitley::test() const {
    constexpr size_t Np = 6, D = 10, num_threads = 1, tid = 0;
    const auto prob = clone();
    prob->set_D(D);
    prob->init();
    core::rpsobc::population pop1;
    pop1.init(Np, D, Np, num_threads);

    pop1.load(0, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 0);
    pop1.load(1, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 45.99476941318602);
    pop1.load(2, {-1, 1, -1, 1, -1, 1, -1, 1, -1, 1}, 2105.2310646932024);
    pop1.load(3, {1.02, 0.98, 1.01, 0.99, 1.03, 0.97, 1.00, 1.01, 0.98, 1.02}, 3.5051645466277077);
    pop1.load(4, {0.5, -0.3, 1.2, 0.8, -0.7, 0.1, 0.9, -1.1, 0.4, 1.5}, 1371.0342514009221);
    pop1.load(5, {-10.24, 10.24, 5.5, -3.2, 7.1, -8.4, 2.6, 0.3, -6.7, 9.9}, 9311171025.768425);

    core::rpsobc::population pop2(pop1);

    core::rpsobc::evaluator::cpu cpu(dynamic_cast<problem &>(*prob), num_threads, Np);
    pop2.invalidate_fitness();
    cpu.async_evaluate(pop2, 0, pop2.size(), tid);
    cpu.wait_for_evaluation(tid);

    bool passed = true;

    if (!pop1.app_equal(pop2)) {
        std::cerr << get_name() << " CPU FAILED" << std::endl;
        passed = false;
    }

#ifdef SSCE_CUDA_VERSION
    for (auto mode = gpu_mode_t::thread; mode <= gpu_mode_t::block;
         mode = static_cast<gpu_mode_t>(static_cast<int>(mode) + 1)) {
        prob->set_gpu_mode(mode);
        core::rpsobc::evaluator::cuda cuda(dynamic_cast<problem &>(*prob), num_threads, Np, {0});
        pop2.invalidate_fitness();
        cuda.async_evaluate(pop2, 0, pop2.size(), tid);
        cuda.wait_for_evaluation(tid);
        if (!pop1.app_equal(pop2)) {
            std::cerr << get_name() << " CUDA " << gpu_mode_to_string(mode) << " FAILED "
                      << std::endl;
            passed = false;
        }
    }
#endif

    return passed;
}
} // namespace ssce::rpsobc::problem
