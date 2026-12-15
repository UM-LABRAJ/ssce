/**
 * @file        weierstrass.cu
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

#include "weierstrass.hpp"

namespace ssce::rpsobc::problem {
    namespace {

    __constant__ double c_ak[21];
    __constant__ double c_bk[21];
    __constant__ double sum_const;

    __inline__ __device__ double warp_reduce_sum(double val) {
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xffffffff, val, offset);
        return val;
    }

    __global__ void cuda_weierstrass_thread(const double* __restrict__ x, double* __restrict__ f,
                                            const unsigned int n, const unsigned int D) {
        const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n) return;
        const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
        double sum = 0.0;
        for (unsigned int i = 0; i < D; ++i) {
            const double xi = sol[i] + 0.5;
            #pragma unroll
            for (unsigned int k = 0; k <= 20; ++k)
                sum += c_ak[k] * cos(c_bk[k] * xi);
        }
        f[idx] = sum - sum_const;
    }

    __global__ void cuda_weierstrass_warp(const double* __restrict__ x, double* __restrict__ f,
                                          const unsigned int n, const unsigned int D) {
        const unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned int idx = global_tid >> 5;
        if (idx >= n) return;
        const unsigned int lane = threadIdx.x & 31;
        const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
        double sum = 0.0;
        for (unsigned int i = lane; i < D; i += 32) {
            const double xi = sol[i]+0.5;
            #pragma unroll
            for (unsigned int k = 0; k <= 20; ++k)
                sum += c_ak[k] * cos(c_bk[k] * xi);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) f[idx] = sum - sum_const;
    }

    __global__ void cuda_weierstrass_block(const double *__restrict__ x, double *__restrict__ f, const size_t D) {
        extern __shared__ double sdata[];
        const unsigned int tid = threadIdx.x;
        const unsigned int lane = tid & 31;
        const unsigned int warp = tid >> 5;
        const double *__restrict__ sol = x + static_cast<size_t>(blockIdx.x) * D;
        double sum = 0.0;
        for (unsigned int i = tid; i < D; i += blockDim.x) {
            const double xi = sol[i] + 0.5;
            #pragma unroll
            for (unsigned int k = 0; k <= 20; ++k)
                sum += c_ak[k] * cos(c_bk[k] * xi);
        }

        sum = warp_reduce_sum(sum);
        if (lane == 0) sdata[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            sum = (lane < (blockDim.x + 31) / 32) ? sdata[lane] : 0.0;
            sum = warp_reduce_sum(sum);
            if (lane == 0) f[blockIdx.x] = sum - sum_const;
        }
    }
    } // namespace

    void weierstrass::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);
        cuda_assert(cudaMemcpyToSymbol(c_ak, ak.data(), sizeof(double)*ak.size()));
        cuda_assert(cudaMemcpyToSymbol(c_bk, bk.data(), sizeof(double)*bk.size()));
        cuda_assert(cudaMemcpyToSymbol(sum_const, &sum_const_,sizeof(double)));
    }

    void weierstrass::cuda_evaluate(const double* d_x, double* d_f, const size_t n, cudaStream_t stream) const {
        if (n == 0) return;
        switch (get_gpu_mode()) {
            case gpu_mode_t::thread: {
                constexpr unsigned int threads = 256;
                const unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
                cuda_weierstrass_thread<<<blocks, threads, 0, stream>>>(
                    d_x, d_f, static_cast<unsigned int>(n), static_cast<unsigned int>(get_D()));
                break;
            }
            case gpu_mode_t::warp: {
                constexpr unsigned int threads = 128;
                constexpr unsigned int warps_per_block = threads / 32;
                const unsigned int blocks = static_cast<unsigned int>((n + warps_per_block - 1) / warps_per_block);
                cuda_weierstrass_warp<<<blocks, threads, 0, stream>>>(
                    d_x, d_f, static_cast<unsigned int>(n), static_cast<unsigned int>(get_D()));
                break;
            }
            case gpu_mode_t::block: {
                unsigned int threads = 32;
                while (threads < get_D() && threads < 256) threads <<= 1;
                const size_t shared = ((threads + 31) / 32) * sizeof(double);
                cuda_weierstrass_block<<<n, threads, shared, stream>>>(d_x, d_f, get_D());
                break;
            }
            default: throw std::invalid_argument("Invalid GPU evaluation mode");
        }
    }
}
