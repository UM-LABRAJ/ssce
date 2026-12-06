/**
 * @file        cpu.cpp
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

#include "cpu.hpp"
#include "ssce/core/rpsobc/problem.hpp"
#include <thread>

namespace ssce::core::rpsobc::evaluator {

void cpu::async_evaluate(population &pop, const size_t from, const size_t to,
                         [[maybe_unused]] const size_t tid) {
    prob_.cpu_evaluate(pop, {from, to});
}

void cpu::configure() {
    if (num_threads_ == 0) {
        num_threads_ = std::thread::hardware_concurrency();
        if (num_threads_ > 1)
            --num_threads_;
        if (num_threads_ == 0)
            num_threads_ = 1;
    }
    if (chunk_ == 0)
        chunk_ = MAX_Np_ / num_threads_ + (MAX_Np_ % num_threads_ != 0);
}
} // namespace ssce::core::rpsobc::evaluator