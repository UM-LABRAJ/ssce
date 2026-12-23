/**
 * @file        weierstrass.cpp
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

#include "weierstrass.hpp"
#include <numbers>

#include "ssce/core/rpsobc/evaluator/cpu.hpp"
#include "ssce/core/rpsobc/evaluator/cuda.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::problem {
void weierstrass::init() {
    core::problem::init();
    set_bkt_fitness(0);
    set_min(std::vector(get_D(), -0.5));
    set_max(std::vector(get_D(), 0.5));
    ak.resize(21);
    bk.resize(21);

    ak[0] = 1.0;
    bk[0] = 2.0 * std::numbers::pi;

    for (unsigned int k = 1; k <= 20; ++k) {
        ak[k] = ak[k - 1] * 0.5;
        bk[k] = bk[k - 1] * 3.0;
    }
    sum_const_ = 0.0;
    for (unsigned int k = 0; k <= 20; ++k)
        sum_const_ += ak[k] * std::cos(bk[k] * 0.5);
    sum_const_ *= static_cast<double>(get_D());
}

void weierstrass::register_options(cxxopts::Options &options) {
    problem::register_options(options);
    register_D(options, "10");
}

void weierstrass::benchmark(const std::shared_ptr<core::algorithm> alg,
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

double weierstrass::cpu_evaluate(const double x[]) const {
    const size_t D = get_D();
    double sum = 0.0;
    for (size_t i = 0; i < D; ++i) {
        const double xi = x[i] + 0.5;
        for (size_t k = 0; k <= 20; ++k) {
            sum += ak[k] * std::cos(bk[k] * (xi));
        }
    }
    return sum - sum_const_;
}

bool weierstrass::test() const {
    constexpr size_t Np = 10, D = 10, num_threads = 1, tid = 0;
    const auto prob = clone();
    prob->set_D(D);
    prob->init();
    core::rpsobc::population pop1;
    pop1.init(Np, D, Np, num_threads);

    pop1.load(0, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, 0);
    pop1.load(1,
              {0.0344, 0.0258, -0.0079, -0.0241, 0.0011, -0.0095, 0.0284, -0.0197, -0.0023, 0.0083},
              3.843315565202843);
    pop1.load(2, {0.0408, 0.0005, -0.0218, 0.0256, 0.0118, -0.0249, 0.0410, 0.0483, 0.0310, 0.0402},
              5.752254313775355);
    pop1.load(3,
              {-0.0190, 0.0230, 0.0399, 0.0184, -0.0028, -0.0399, -0.0066, 0.0111, 0.0413, 0.0467},
              5.658426321468512);
    pop1.load(4,
              {-0.0023, 0.0365, -0.0240, 0.0305, 0.0049, -0.0486, 0.0220, -0.0101, 0.0325, 0.0168},
              5.112169861599594);
    pop1.load(
        5, {-0.0499, -0.0006, 0.0368, -0.0256, -0.0175, 0.0370, -0.0309, 0.0068, -0.0261, 0.0468},
        5.687634575020534);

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
