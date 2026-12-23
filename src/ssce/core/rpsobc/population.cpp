/**
 * @file        population.cpp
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

#include "population.hpp"
#include <bit>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>

namespace ssce::core::rpsobc {
namespace {
/// Check the exponent bits, because -Ofast allows the compiler to optimize std::isfinite away.
bool is_finite(const double v) {
    constexpr uint64_t exponent = 0x7ff0000000000000ULL;
    return (std::bit_cast<uint64_t>(v) & exponent) != exponent;
}
} // namespace

void population::erase_solution(const size_t n) {
    const size_t N = size();
    if (N == 0 || n >= N)
        return;
    if (const size_t last = N - 1; n != last) {
        // copy last individual's D_ doubles over index n
        std::copy_n(data.data() + last * D_, D_, data.data() + n * D_);
        fitness[n] = fitness[last];
    }
    // remove last
    data.resize(data.size() - D_);
    fitness.pop_back();
    if (fitness.empty() || chunks.empty() || chunks[0].empty())
        throw std::runtime_error("population empty");
    set_chunks(chunk_size, chunks.size());
}

void population::erase_worst(const size_t N) {
    const size_t Np = size();
    if (N == 0 || Np == 0)
        return;
    if (N >= Np) {
        data.clear();
        fitness.clear();
        return;
    }

    size_t last = Np - 1;
    for (size_t i = 0; i < N; i++) {
        size_t worst_ind = 0;
        for (size_t j = 1; j <= last; j++) {
            if (fitness[j] > fitness[worst_ind])
                worst_ind = j;
        }
        // move the current last element into the worst slot
        std::copy_n(data.data() + last * D_, D_, data.data() + worst_ind * D_);
        fitness[worst_ind] = fitness[last];
        --last;
    }
    // resize to keep only the first (Np - N) individuals
    data.resize((Np - N) * D_);
    fitness.resize(Np - N);
    if (fitness.empty() || chunks.empty() || chunks[0].empty())
        throw std::runtime_error("population empty");
    set_chunks(chunk_size, chunks.size());
}

void population::erase_worst_keep_order(const size_t N) {
    const size_t SIZE = size();
    if (N == 0 || SIZE == 0)
        return;

    if (N >= SIZE) {
        data.resize(0);
        fitness.resize(0);
        return;
    }

    std::vector<std::size_t> idx(SIZE);
    std::iota(idx.begin(), idx.end(), 0);
    std::ranges::nth_element(
        idx, idx.begin() + static_cast<long>(N),
        [&](const size_t a, const size_t b) { return fitness[a] > fitness[b]; });

    std::vector<unsigned char> mark(SIZE, 0);
    for (std::size_t i = 0; i < N; ++i)
        mark[idx[i]] = 1;

    std::size_t write = 0;
    for (std::size_t read = 0; read < SIZE; read++) {
        if (!mark[read]) {
            if (write != read) {
                std::copy_n(data.data() + read * D_, D_, data.data() + write * D_);
                fitness[write] = fitness[read];
            }
            ++write;
        }
    }
    data.resize(write * D_);
    fitness.resize(write);
    if (fitness.empty() || chunks.empty() || chunks[0].empty())
        throw std::runtime_error("population empty");
    set_chunks(chunk_size, chunks.size());
}

void population::add(const size_t n) {
    if (fitness.capacity() < fitness.size() + n)
        throw std::runtime_error("population resizing failed");
    data.resize(data.size() + n * D_);
    fitness.resize(fitness.size() + n);
    set_chunks(chunk_size, chunks.size());
}

void population::set_chunks(const size_t chunk, const size_t num_threads) {
    if (num_threads == 0)
        throw std::runtime_error("Number of threads is 0");
    if (chunk == 0)
        throw std::runtime_error("Chunk size is 0");
    chunk_size = chunk;
    chunks.clear();
    chunks.resize(num_threads);

    const size_t N = size();
    const size_t base = N / num_threads;
    const size_t rem = N % num_threads;
    for (size_t tid = 0; tid < num_threads; ++tid) {
        const size_t start = tid * base + std::min(tid, rem);
        const size_t end = start + base + (tid < rem ? 1 : 0);
        if (const size_t sub_size = end - start; sub_size == 0)
            break;
        for (size_t ci = start; ci < end; ci += chunk)
            chunks[tid].push_back({ci, std::min(ci + chunk, end)});
    }
}

bool population::app_equal(const population &pop, const size_t start, size_t end) const {
    if (this->size() != pop.size())
        throw std::runtime_error("Different population sizes");
    bool passed{true};
    if (end == 0)
        end = pop.size();
    for (size_t i = start; i < end; i++) {
        const double diff = std::abs(this->fit(i) - pop.fit(i));
        if (const double tol =
                std::max(1e-9, 1e-6 * std::max(std::abs(this->fit(i)), std::abs(pop.fit(i))));
            !is_finite(this->fit(i)) || !is_finite(pop.fit(i)) || diff > tol) {
            std::cerr << std::setprecision(15) << "Different values (" << i << "): " << this->fit(i)
                      << " / " << pop.fit(i) << " diff: " << diff << " tol: " << tol << std::endl;
            passed = false;
        }
    }
    return passed;
}

size_t population::replace_most_similar(const std::vector<double> &sol, const double fitness) {
    if (sol.size() != D_)
        throw std::runtime_error("Solution size does not match population dimensionality");
    auto euclid2 = [](const double a[], const double b[], const size_t D) {
        return std::transform_reduce(a, a + D, b, 0.0, std::plus<double>{},
                                     [](const double x, const double y) {
                                         const double d = x - y;
                                         return d * d;
                                     });
    };
    size_t min_idx = 0;
    double min_d = euclid2(sol.data(), ind(0), D_);
    for (size_t i = 1; i < size(); i++) {
        if (const double d = euclid2(sol.data(), ind(i), D_); d < min_d) {
            min_idx = i;
            min_d = d;
        }
    }
    load(min_idx, sol, fitness);
    return min_idx;
}

void population::resize(const size_t Np, const size_t D) {
    reserve_data(Np, D);
    resize_data(Np, D);
    set_chunks(chunk_size, chunks.size());
}

void population::resize_data(const size_t Np, const size_t D) {
    if (fitness.capacity() < Np)
        throw std::runtime_error("population resizing failed");
    D_ = D;
    data.resize(Np * D);
    fitness.resize(Np);
}
} // namespace ssce::core::rpsobc