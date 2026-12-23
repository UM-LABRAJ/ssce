/**
 * @file        rastrigin.cpp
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

#include "rastrigin.hpp"
#include <numbers>
#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
void rastrigin::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    register_D(options, "10");
}

void rastrigin::init() {
    core::problem::init();
    set_bkt_fitness(0);
    set_min(std::vector(get_D(), -5.12));
    set_max(std::vector(get_D(), 5.12));
}

void rastrigin::benchmark(std::shared_ptr<core::algorithm> alg, std::vector<run_t> &to_do) const {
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

double rastrigin::cpu_evaluate(const double x[]) const {
    constexpr double TWO_PI = 2.0 * std::numbers::pi;
    double sum = 0.0;
    for (size_t j = 0; j < get_D(); j++)
        sum += x[j] * x[j] - 10 * std::cos(TWO_PI * x[j]);
    return static_cast<double>(10 * get_D()) + sum;
}

bool rastrigin::test() const {
    constexpr size_t Np = 10, D = 10, num_threads = 1, tid = 0;
    const auto prob = clone();
    prob->set_D(D);
    prob->init();
    core::rpsobc::population pop1;
    pop1.init(Np, D, Np, num_threads);

    pop1.load(0, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0);
    pop1.load(1, {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}, 10);
    pop1.load(2, {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}, 202.5);
    pop1.load(3, {1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, 5);
    pop1.load(4, {0.12, -0.08, 0.05, -0.11, 0.03, 0.07, -0.02, 0.09, -0.04, 0.01},
              9.88128113895678);
    pop1.load(5, {-0.20, 0.15, -0.10, 0.05, -0.07, 0.12, 0.08, -0.03, 0.06, -0.09},
              20.8796022061223);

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
