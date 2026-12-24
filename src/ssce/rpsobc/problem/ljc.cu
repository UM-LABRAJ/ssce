/**
 * @file        ljc.cu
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

#include "ljc.hpp"

namespace ssce::rpsobc::problem {
    namespace cuda_ljc {
        __device__ __forceinline__ double coord(const double* solution, const unsigned int k) {
            if (k < 5) return 0.0;
            if (k == 5) return solution[0];
            if (k == 6) return 0.0;
            return solution[k - 6];
        }

        __global__ void evaluate_thread(const double x[], double f[], const size_t n, const size_t D) {
            const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= n) return;
            unsigned int d = D + 6;
            if (D == 1) d = 6;
            const double* solution = &x[D * idx];
            double energy = 0.0;
            for (unsigned int i = 0; i < d - 1; i += 3) {
                const double xi = coord(solution, i);
                const double yi = coord(solution, i + 1);
                const double zi = coord(solution, i + 2);
                for (unsigned int j = i + 3; j < d; j += 3) {
                    const double xj = coord(solution, j);
                    const double yj = coord(solution, j + 1);
                    const double zj = coord(solution, j + 2);
                    const double xd = xi - xj;
                    const double yd = yi - yj;
                    const double zd = zi - zj;
                    const double ed = xd * xd + yd * yd + zd * zd;
                    double ud = ed * ed * ed;
                    if (ud < 1.0e-8) ud = 1.0e-8;
                    energy += 1.0 / (ud * ud) - 1.0 / ud;
                }
            }
            f[idx] = 4.0 * energy;
        }

        /*
         * Generic kernel that uses dynamic shared memory. Shared memory layout:
         *   double *energy = shm;                // length = blockDim.x (one per thread)
         *   double *s      = shm + blockDim.x;   // length = D + 6
         * Launcher must provide sharedBytes >= sizeof(double) * (blockDim.x + D + 6).
         */
        __global__
        void evaluate_block(const double x[], double f[], const size_t D) {
            assert(D/3 < 10000); // sanity check for buffer sizing
            const unsigned int tid = threadIdx.x;
            unsigned int d = D + 6;
            if (D == 1) d = 6;

            const double *solution = &x[D * blockIdx.x];
            extern __shared__ double shm[]; // dynamic shared memory in doubles
            double *energy = shm; // [0 .. blockDim.x-1]
            double *s = shm + blockDim.x; // [blockDim.x .. blockDim.x + (D+6)-1]

            // initialize energy and fill s buffer with padded coordinates
            energy[tid] = 0.0;
            for (unsigned int i = tid; i < static_cast<unsigned int>(D + 6); i += blockDim.x) {
                if (i < 7) {
                    s[i] = 0.0;
                    if (i == 5) s[i] = solution[0];
                } else if (i < D + 6) {
                    s[i] = solution[i - 6];
                }
            }
            __syncthreads();

            if (tid < d - 1) {
                for (unsigned int i = 3 * tid; i < d - 1; i += 3 * blockDim.x) {
                    for (unsigned int j = i + 3; j < d; j += 3) {
                        const double xd = s[i] - s[j];
                        const double yd = s[i + 1] - s[j + 1];
                        const double zd = s[i + 2] - s[j + 2];
                        const double ed = xd * xd + yd * yd + zd * zd;
                        double ud = ed * ed * ed;
                        if (ud < 1.0e-8) ud = 1.0e-8;
                        energy[tid] += 1.0 / (ud * ud) - 1.0 / ud;
                    }
                }
            } else {
                energy[tid] = 0.0;
            }
            __syncthreads();

            // Generic pairwise reduction that works for arbitrary blockDim.x
            // (we check bounds to support non-power-of-two block sizes)
            for (unsigned int sstep = blockDim.x / 2; sstep > 0; sstep >>= 1) {
                if (tid < sstep) {
                    if (const unsigned int idx = tid + sstep; idx < static_cast<unsigned int>(blockDim.x))
                        energy[tid] += energy[idx];
                }
                __syncthreads();
            }

            if (tid == 0) f[blockIdx.x] = 4.0 * energy[0];
        }
    }

    size_t ljc::cuda_block_threads() const {
        if (get_gpu_mode() == gpu_mode_t::warp) return 32;
        return std::min(static_cast<size_t>(1024), gpu_threads(get_D()));
    }

    void ljc::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);
        // In the mode thread, the coordinates are not copied to shared memory.
        if (get_gpu_mode() == gpu_mode_t::thread) return;
        int shared_limit = 0;
        cuda_assert(cudaDeviceGetAttribute(&shared_limit, cudaDevAttrMaxSharedMemoryPerBlock,
                                           static_cast<int>(device_id)));
        // One value per thread for the energy and three coordinates per atom, see evaluate_block.
        const auto max_atoms = [shared_limit](const size_t threads) {
            const size_t max_values = static_cast<size_t>(shared_limit) / sizeof(double);
            return max_values > threads ? (max_values - threads) / 3 : 0;
        };
        const size_t max_N = max_atoms(cuda_block_threads());
        if (N_ > max_N)
            throw std::invalid_argument(
                "LJC with cudaMode " + gpu_mode_to_string(get_gpu_mode()) + " supports at most " +
                std::to_string(max_N) + " atoms on CUDA device " + std::to_string(device_id) + " (" +
                std::to_string(shared_limit) + " bytes of shared memory per block), got N = " +
                std::to_string(N_) + "; use " +
                (N_ <= max_atoms(32) ? "cudaMode warp or thread" : "cudaMode thread"));
    }

    void ljc::cuda_evaluate(const double* d_x, double* d_f, const size_t n,  cudaStream_t stream) const {
        if (n == 0) return;
        switch (get_gpu_mode()) {
            case gpu_mode_t::thread: {
                constexpr size_t threads = 256;
                const size_t blocks = (n + threads - 1) / threads;
                cuda_ljc::evaluate_thread<<<blocks, threads, 0, stream>>>(d_x, d_f, n, get_D());
                break;
            }
            case gpu_mode_t::warp:
            case gpu_mode_t::block: {
                const size_t threads = cuda_block_threads();
                const size_t shared = sizeof(double) * (threads + get_D() + 6);
                cuda_ljc::evaluate_block<<<n, threads, shared, stream>>>(d_x, d_f, get_D());
                break;
            }
            default: throw std::invalid_argument("Invalid GPU evaluation mode");
        }
    }
}
