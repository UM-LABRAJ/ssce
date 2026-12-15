/**
 * @file        rastrigin.cu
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


#include "rastrigin.hpp"

namespace ssce::rpsobc::problem {
    namespace {
        __inline__ __device__ double warp_reduce_sum(double val) {
            for (int offset = 16; offset > 0; offset >>= 1)
                val += __shfl_down_sync(0xffffffff, val, offset);
            return val;
        }

        __global__ void cuda_rastrigin_thread(const double* __restrict__ x, double* __restrict__ f,
                                              const unsigned int n, const unsigned int D) {
            const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n) return;
            const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
            constexpr double TWO_PI = 2.0 * std::numbers::pi;
            double sum = 0.0;
            for (unsigned int k = 0; k < D; ++k) sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);
            f[idx] = 10.0 * D + sum;
        }

        __global__ void cuda_rastrigin_warp(const double* __restrict__ x, double* __restrict__ f,
                                            const unsigned int n, const unsigned int D) {
            const unsigned int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned int idx = global_tid >> 5;
            if (idx >= n) return;
            const unsigned int lane = threadIdx.x & 31;
            const double* __restrict__ sol = x + static_cast<size_t>(idx) * D;
            constexpr double TWO_PI = 2.0 * std::numbers::pi;
            double sum = 0.0;
            for (unsigned int k = lane; k < D; k += 32) sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);
            sum = warp_reduce_sum(sum);
            if (lane == 0) f[idx] = 10.0 * D + sum;
        }

        __global__ void cuda_rastrigin_block(const double* __restrict__ x, double* __restrict__ f,
                                             const unsigned int D) {
            extern __shared__ double sdata[];

            const unsigned int tid = threadIdx.x;
            const unsigned int lane = tid & 31;
            const unsigned int warp = tid >> 5;
            const double *__restrict__ sol = x + static_cast<size_t>(blockIdx.x) * D;
            constexpr double TWO_PI = 2.0 * std::numbers::pi;

            double sum = 0.0;
            for (unsigned int k = tid; k < D; k += blockDim.x)
                sum += sol[k] * sol[k] - 10.0 * cos(TWO_PI * sol[k]);

            sum = warp_reduce_sum(sum);
            if (lane == 0) sdata[warp] = sum;
            __syncthreads();
            if (warp == 0) {
                sum = (lane < (blockDim.x + 31) / 32) ? sdata[lane] : 0.0;
                sum = warp_reduce_sum(sum);
                if (lane == 0) f[blockIdx.x] = 10.0 * D + sum;
            }
        }
    } // namespace

    void rastrigin::cuda_evaluate(const double* d_x, double* d_f, const size_t n, cudaStream_t stream) const {
        if (n == 0) return;
        switch (get_gpu_mode()) {
            case gpu_mode_t::thread: {
                constexpr unsigned int threads = 256;
                const unsigned int blocks = ((n + threads - 1) / threads);
                cuda_rastrigin_thread<<<blocks, threads, 0, stream>>>(d_x, d_f, n,get_D());
                break;
            }
            case gpu_mode_t::warp: {
                constexpr unsigned int threads = 128;
                constexpr unsigned int warps_per_block = threads / 32;
                const unsigned int blocks = ((n + warps_per_block - 1) / warps_per_block);
                cuda_rastrigin_warp<<<blocks, threads, 0, stream>>>(d_x, d_f, n, get_D());
                break;
            }
            case gpu_mode_t::block: {
                unsigned int threads = 32;
                while (threads < get_D() && threads < 256) threads <<= 1;
                const size_t shared = ((threads + 31) / 32) * sizeof(double);
                cuda_rastrigin_block<<<n, threads, shared, stream>>>(d_x, d_f, get_D());
                break;
            }
            default: throw std::invalid_argument("Invalid GPU evaluation mode");
        }
    }
}
