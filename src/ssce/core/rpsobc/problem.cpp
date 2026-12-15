/**
 * @file        problem.cpp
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

#include "problem.hpp"
#include "evaluator/cuda.hpp"

namespace ssce::core::rpsobc {

void problem::cpu_evaluate(population &pop, const bound_t b) const {
    for (size_t i = b.start; i < b.end; i++)
        pop.fit(i) = cpu_evaluate(pop.ind(i));
}

#ifdef SSCE_CUDA_VERSION
std::vector<double>
problem::flatten_3D_matrix(const std::vector<std::vector<std::vector<double>>> &matrix) {
    size_t total_size = 0;
    for (const auto &mat2d : matrix) {
        for (const auto &mat1d : mat2d)
            total_size += mat1d.size();
    }
    std::vector<double> result;
    result.reserve(total_size);
    for (const auto &mat2d : matrix) {
        for (const auto &mat1d : mat2d)
            result.insert(result.end(), mat1d.begin(), mat1d.end());
    }
    return result;
}

std::vector<double> problem::flatten_2D_matrix(const std::vector<std::vector<double>> &matrix) {
    if (matrix.empty())
        return {};
    std::vector<double> flat;
    flat.reserve(matrix.size() * matrix.front().size());
    for (const auto &row : matrix)
        flat.insert(flat.end(), row.begin(), row.end());
    return flat;
}

std::vector<uint> problem::flatten_size_matrix(const std::vector<std::vector<size_t>> &matrix) {
    if (matrix.empty())
        return {};
    std::vector<uint> flat;
    flat.reserve(matrix.size() * matrix.front().size());
    for (const auto &row : matrix) {
        for (const auto &v : row)
            flat.push_back(static_cast<uint>(v));
    }
    return flat;
}

std::vector<double> problem::flatten_padded_vectors(const std::vector<std::vector<double>> &vectors,
                                                    const size_t stride) {
    if (vectors.empty())
        return {};
    std::vector flat(vectors.size() * stride, 0.0);
    for (size_t i = 0; i < vectors.size(); ++i)
        std::ranges::copy(vectors[i], flat.begin() + static_cast<std::ptrdiff_t>(i * stride));
    return flat;
}
#endif
} // namespace ssce::core::rpsobc
