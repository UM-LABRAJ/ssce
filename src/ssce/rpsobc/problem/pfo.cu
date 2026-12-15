/**
 * @file        pfo.cu
 * @author      Borko Bošković
 * @email       borko.boskovic@um.si
 * @copyright   (c) 2026
 * @license     GPL-3.0-only
 *
 * This file is part of Scalable Stochastic Computing Environment.
 *
 * Scalable Stochastic Computing Environment is free software: you can redistribute it and/or modify it under the terms of the
 * GNU General Public License version 3 as published by the Free Software Foundation.
 *
 * Scalable Stochastic Computing Environment is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
 * even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */


#include "pfo.hpp"

namespace ssce::rpsobc::problem {

    namespace cuda_pfo {
        __constant__ char c_primary[pfo::max_pfo_length];

        __global__ void evaluate_thread(const double solution[], double f[], const unsigned int n, const unsigned int D) {
            const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n) return;
            const unsigned int L = (D + 5) / 2;
            struct point {
                double x, y, z;
            };
            point tertiary[pfo::max_pfo_length]{};
            double cos_theta[pfo::max_pfo_length]{};
            const double* theta = &solution[idx * D];
            const double* beta = &solution[idx * D + L - 2];

            for (unsigned int i = 0; i < L - 2; ++i) cos_theta[i] = std::cos(theta[i]);

            tertiary[0] = {0, 0, 0};
            tertiary[1] = {0, 1, 0};
            tertiary[2] = {cos_theta[0], 1 + sin(theta[0]), 0};
            for (unsigned int i = 3; i < L; ++i) {
                tertiary[i].x = tertiary[i - 1].x + cos_theta[i - 2] * std::cos(beta[i - 3]);
                tertiary[i].y = tertiary[i - 1].y + std::sin(theta[i - 2]) * std::cos(beta[i - 3]);
                tertiary[i].z = tertiary[i - 1].z + std::sin(beta[i - 3]);
            }

            double e1 = 0.0;
            double e2 = 0.0;
            for (unsigned int i = 0; i < L - 2; ++i) {
                e1 += 1.0 - cos_theta[i];
                for (unsigned int j = i + 2; j < L; ++j) {
                    double c;
                    switch (c_primary[i] + c_primary[j]) {
                        case 130: c = 1.0; break;
                        case 131: c = -0.5; break;
                        case 132: c = 0.5; break;
                        default: c = 0.0; break;
                    }
                    const double x = tertiary[i].x - tertiary[j].x;
                    const double y = tertiary[i].y - tertiary[j].y;
                    const double z = tertiary[i].z - tertiary[j].z;
                    const double d = x * x + y * y + z * z;
                    const double p = 1.0 / (d * d * d);
                    e2 += p * p - c * p;
                }
            }
            f[idx] = e1 / 4.0 + 4.0 * e2;
        }

        __global__ void evaluate_warp(const double solution[], double f[], const unsigned int n, const unsigned int D) {
            const unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned int idx = global_tid >> 5;
            const unsigned int lane = threadIdx.x & 31;
            const unsigned int L = (D + 5) / 2;
            if (idx >= n) return;
            struct point {
                double x, y, z;
            };
            __shared__ point tertiary[4][pfo::max_pfo_length];
            __shared__ double cos_theta[4][pfo::max_pfo_length];
            const unsigned int warp = threadIdx.x >> 5;
            const double* theta = &solution[idx * D];
            const double* beta = &solution[idx * D + L - 2];

            if (lane == 0) {
                for (unsigned int i = 0; i < L - 2; ++i) cos_theta[warp][i] = std::cos(theta[i]);
                tertiary[warp][0] = {0, 0, 0};
                tertiary[warp][1] = {0, 1, 0};
                tertiary[warp][2] = {cos_theta[warp][0], 1 + sin(theta[0]), 0};
                for (unsigned int i = 3; i < L; ++i) {
                    tertiary[warp][i].x = tertiary[warp][i - 1].x + cos_theta[warp][i - 2] * std::cos(beta[i - 3]);
                    tertiary[warp][i].y = tertiary[warp][i - 1].y + std::sin(theta[i - 2]) * std::cos(beta[i - 3]);
                    tertiary[warp][i].z = tertiary[warp][i - 1].z + std::sin(beta[i - 3]);
                }
            }
            __syncwarp();

            double e1 = 0.0;
            double e2 = 0.0;
            for (unsigned int i = lane; i < L - 2; i += 32) {
                e1 += 1.0 - cos_theta[warp][i];
                for (unsigned int j = i + 2; j < L; ++j) {
                    double c;
                    switch (c_primary[i] + c_primary[j]) {
                        case 130: c = 1.0; break;
                        case 131: c = -0.5; break;
                        case 132: c = 0.5; break;
                        default: c = 0.0; break;
                    }
                    const double x = tertiary[warp][i].x - tertiary[warp][j].x;
                    const double y = tertiary[warp][i].y - tertiary[warp][j].y;
                    const double z = tertiary[warp][i].z - tertiary[warp][j].z;
                    const double d = x * x + y * y + z * z;
                    const double p = 1.0 / (d * d * d);
                    e2 += p * p - c * p;
                }
            }

            for (unsigned int offset = 16; offset > 0; offset >>= 1) {
                e1 += __shfl_down_sync(0xffffffff, e1, offset);
                e2 += __shfl_down_sync(0xffffffff, e2, offset);
            }
            if (lane == 0) f[idx] = e1 / 4.0 + 4.0 * e2;
        }

        __device__ void pfo_warp_reduce(volatile double *e1, volatile double *e2, const unsigned int tid) {
            e1[tid] = e1[tid] + e1[tid + 32];
            e1[tid] = e1[tid] + e1[tid + 16];
            e1[tid] = e1[tid] + e1[tid + 8];
            e1[tid] = e1[tid] + e1[tid + 4];
            e1[tid] = e1[tid] + e1[tid + 2];
            e1[tid] = e1[tid] + e1[tid + 1];
            e2[tid] = e2[tid] + e2[tid + 32];
            e2[tid] = e2[tid] + e2[tid + 16];
            e2[tid] = e2[tid] + e2[tid + 8];
            e2[tid] = e2[tid] + e2[tid + 4];
            e2[tid] = e2[tid] + e2[tid + 2];
            e2[tid] = e2[tid] + e2[tid + 1];
        }

        __global__
        void evaluate_block(const double solution[], double f[], const unsigned int D) {
            assert(blockDim.x>=64);
            const unsigned int L = (D + 5) / 2;
            struct point {
                double x, y, z;
            };
            __shared__ point tertiary[pfo::max_pfo_length];
            __shared__ double cos_theta[pfo::max_pfo_length], e1[pfo::max_pfo_length], e2[pfo::max_pfo_length];
            const double *const theta = &solution[blockIdx.x * D];
            const double *const beta = &solution[blockIdx.x * D + L - 2];
            const unsigned int tid = threadIdx.x;

            if (tid < L - 2) cos_theta[tid] = std::cos(theta[tid]);
            __syncthreads();

            switch (tid) {
                case 0: { tertiary[0].x = 0; break; }
                case 1: { tertiary[0].y = 0; break; }
                case 2: { tertiary[0].z = 0; break; }
                case 3: { tertiary[1].x = 0; break; }
                case 4: { tertiary[1].y = 1; break; }
                case 5: { tertiary[1].z = 0; break; }
                case 6: { tertiary[2].x = cos_theta[0]; break; }
                case 7: { tertiary[2].y = 1 + sin(theta[0]); break; }
                case 8: { tertiary[2].z = 0; break; }
                default: { break; }
            };
            __syncthreads();

            switch (tid) {
                case 0: {
                    for (size_t i = 3; i < L; i++)
                        tertiary[i].x = tertiary[i - 1].x + cos_theta[i - 2] * std::cos(beta[i - 3]);
                    break;
                }
                case 1: {
                    for (size_t i = 3; i < L; i++)
                        tertiary[i].y = tertiary[i - 1].y + std::sin(theta[i - 2]) * std::cos(beta[i - 3]);
                    break;
                }
                case 2: {
                    for (size_t i = 3; i < L; i++)
                        tertiary[i].z = tertiary[i - 1].z + std::sin(beta[i - 3]);
                    break;
                }
                default: { break; }
            };
            __syncthreads();

            if (tid < L - 2) {
                double c;
                e1[tid] = 1 - cos_theta[tid];
                e2[tid] = 0;
                for (size_t j = tid + 2; j < L; j++) {
                    switch (c_primary[tid] + c_primary[j]) {
                        case 130: { c = 1; break; }
                        case 131: { c = -0.5; break; }
                        case 132: { c = 0.5; break; }
                        default: { c = 0; assert(0); }
                    }
                    const double x = tertiary[tid].x - tertiary[j].x;
                    const double y = tertiary[tid].y - tertiary[j].y;
                    const double z = tertiary[tid].z - tertiary[j].z;
                    const double d = x * x + y * y + z * z;
                    const double p = 1 / (d * d * d);
                    e2[tid] += p * p - c * p;
                }
            } else {
                e1[tid] = 0;
                e2[tid] = 0;
            }

            __syncthreads();
            for (unsigned int s = blockDim.x / 2; s > 32; s >>= 1) {
                if (tid < s) {
                    e1[tid] += e1[tid + s];
                    e2[tid] += e2[tid + s];
                }
                __syncthreads();
            }
            if (tid < 32) pfo_warp_reduce(e1, e2, tid);
            __syncthreads();

            f[blockIdx.x] = e1[0] / 4 + 4 * e2[0];
        }
    }

    void pfo::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);
        cuda_assert(cudaMemcpyToSymbol(cuda_pfo::c_primary, primary.data(), sizeof(char) * primary.size()));
    }

    void pfo::cuda_evaluate(const double* d_x, double* d_f, const size_t n, cudaStream_t stream) const {
        if (n == 0) return;
        switch (get_gpu_mode()) {
            case gpu_mode_t::thread: {
                constexpr unsigned int threads = 256;
                const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
                cuda_pfo::evaluate_thread<<<blocks, threads, 0, stream>>>(d_x, d_f, static_cast<unsigned int>(n),
                                                                          static_cast<unsigned int>(get_D()));
                break;
            }
            case gpu_mode_t::warp: {
                constexpr unsigned int threads = 128;
                constexpr unsigned int warps_per_block = threads / 32;
                const unsigned int blocks = static_cast<unsigned int>((n + warps_per_block - 1) / warps_per_block);
                cuda_pfo::evaluate_warp<<<blocks, threads, 0, stream>>>(d_x, d_f, static_cast<unsigned int>(n),
                                                                        static_cast<unsigned int>(get_D()));
                break;
            }
            case gpu_mode_t::block: {
                const size_t L = (get_D() + 5) / 2;
                size_t threads = 64;
                while (threads < L - 2 && threads < 128) threads <<= 1;
                cuda_pfo::evaluate_block<<<n, threads, 0, stream>>>(d_x, d_f, static_cast<unsigned int>(get_D()));
                break;
            }
            default: throw std::invalid_argument("Invalid GPU evaluation mode");
        }
    }
}
