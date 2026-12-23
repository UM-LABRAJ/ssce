/**
 * @file        cec13lsgo.cu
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

#include "cec13lsgo.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace ssce::rpsobc::problem {
    namespace cec13lsgo_cuda {
        constexpr unsigned int max_D = 1000;
        constexpr unsigned int max_s_size = 20;
        constexpr unsigned int max_group_size = 100;

        __constant__ double c_optimum[max_D];
        __constant__ int c_permutation[max_D];
        __constant__ double c_r25[25 * 25];
        __constant__ double c_r50[50 * 50];
        __constant__ int c_s[max_s_size];
        __constant__ double c_w[max_s_size];
        __constant__ double c_ovector_vec[max_s_size * max_group_size];
        __constant__ const double *c_r100 = nullptr;
        __constant__ unsigned int c_s_size = 0;
        __constant__ unsigned int c_overlap = 0;

        __device__
        inline int sign(const double x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }

        __device__
        inline double hat(const double x) { return (x == 0.0) ? 0.0 : log(fabs(x)); }

        __device__
        inline double c1(const double x) { return (x > 0.0) ? 10.0 : 5.5; }

        __device__
        inline double c2(const double x) { return (x > 0.0) ? 7.9 : 3.1; }

        __device__
        void transform_osz(double x[], const double D) {
            for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) {
                const double h = hat(x[i]);
                x[i] = sign(x[i]) * std::exp(h + 0.049 * (std::sin(c1(x[i]) * h) + sin(c2(x[i]) * h)));
            }
            __syncthreads();
        }

        __device__
        void transform_asy(double x[], const double beta, const unsigned int D) {
            for (unsigned int i = threadIdx.x; i < D; i += blockDim.x)
                x[i] = (x[i] > 0) ? std::pow(x[i], 1 + beta * i / (D - 1.0) * std::sqrt(x[i])) : x[i];
            __syncthreads();
        }

        __device__
        void lambda(double x[], const double alpha, const unsigned int D) {
            for (unsigned int i = threadIdx.x; i < D; i += blockDim.x) x[i] = x[i] * std::pow(alpha, 0.5 * i / (D - 1.0));
            __syncthreads();
        }

        __device__
        inline double load_rotation_value(const double *mat, const unsigned int idx, const bool read_only_global) {
            return read_only_global ? __ldg(mat + idx) : mat[idx];
        }

        __device__
        void rotateVector(const double x[], double r[], const int gs, int &c) {
            const double *mat = nullptr;
            bool read_only_global = false;
            if (gs == 25) mat = c_r25;
            else if (gs == 50) mat = c_r50;
            else if (gs == 100) {
                mat = c_r100;
                read_only_global = true;
            }

            const unsigned int tid = threadIdx.x;
            for (unsigned int row = tid; row < gs; row += blockDim.x) {
                double sum = 0;
                const unsigned int base_row = row * gs;
                for (int j = 0; j < gs; ++j) {
                    const int perm_idx = c_permutation[c + j];
                    const double zj = x[perm_idx];
                    sum += zj * load_rotation_value(mat, base_row + j, read_only_global);
                }
                r[row] = sum;
            }
            c += gs;
            __syncthreads();
        }

        __device__
        void rotateVectorConform(const double x[], const unsigned int i, double r[], const int gs, unsigned int &c) {
            const double *mat = nullptr;
            bool read_only_global = false;
            if (gs == 25) mat = c_r25;
            else if (gs == 50) mat = c_r50;
            else if (gs == 100) {
                mat = c_r100;
                read_only_global = true;
            }

            const unsigned int tid = threadIdx.x;
            for (unsigned int row = tid; row < gs; row += blockDim.x) {
                double sum = 0.0;
                const unsigned int base_row = row * gs;

                const unsigned int start = c - i * c_overlap;
                const unsigned int end = c + gs - i * c_overlap;

                for (unsigned int j = start; j < end; ++j) {
                    const int perm_idx = c_permutation[j];
                    const double zj = x[perm_idx];
                    sum += zj * load_rotation_value(mat, base_row + (j - start), read_only_global);
                }
                r[row] = sum;
            }
            c += gs;
            __syncthreads();
        }

        __device__
        void rotateVectorConflict(const double x[], const unsigned int i, double r[], const int gs, unsigned int &c) {
            const double *mat = nullptr;
            bool read_only_global = false;
            if (gs == 25) mat = c_r25;
            else if (gs == 50) mat = c_r50;
            else if (gs == 100) {
                mat = c_r100;
                read_only_global = true;
            }

            const double *ovec = &c_ovector_vec[i * max_group_size];
            const unsigned int tid = threadIdx.x;
            for (unsigned int row = tid; row < gs; row += blockDim.x) {
                double sum = 0.0;
                const unsigned int base_row = row * gs;

                const unsigned int start = c - i * c_overlap;
                const unsigned int end = c + gs - i * c_overlap;

                for (unsigned int j = start; j < end; ++j) {
                    const unsigned int local_j = j - start;
                    const unsigned int perm_idx = c_permutation[j];
                    const double zj = x[perm_idx] - ovec[local_j];
                    sum += zj * load_rotation_value(mat, base_row + local_j, read_only_global);
                }
                r[row] = sum;
            }
            c += gs;
            __syncthreads();
        }

        template<unsigned int blockSize>
        __device__ void warpReduce(volatile double *sdata, unsigned int tid) {
            if (blockSize >= 64 && tid + 32 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 32];
            if (blockSize >= 32 && tid + 16 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 16];
            if (blockSize >= 16 && tid + 8 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 8];
            if (blockSize >= 8 && tid + 4 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 4];
            if (blockSize >= 4 && tid + 2 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 2];
            if (blockSize >= 2 && tid + 1 < blockDim.x) sdata[tid] = sdata[tid] + sdata[tid + 1];
        }

        __device__
        void elliptic(double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            transform_osz(sol, D);
            double sum = 0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                sum += std::pow(1.0e6, i / (D - 1.0)) * sol[i] * sol[i];
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void rastrigin(double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            transform_osz(sol, D);
            transform_asy(sol, 0.2, D);
            lambda(sol, 10, D);

            double sum = 0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                sum += sol[i] * sol[i] - 10 * std::cos(2 * std::numbers::pi * sol[i]) + 10;
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void ackley(double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            transform_osz(sol, D);
            transform_asy(sol, 0.2, D);
            lambda(sol, 10, D);
            double sum1 = 0, sum2 = 0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                sum1 += (sol[i] * sol[i]);
                sum2 += std::cos(2.0 * std::numbers::pi * sol[i]);
            }
            sdata[1][tid] = sum1;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) sum1 = sdata[1][0];
            sdata[1][tid] = sum2;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) {
                sdata[1][0] = -20.0 * std::exp(-0.2 * std::sqrt(sum1 / D)) -
                              std::exp(sdata[1][0] / D) + 20.0 + std::numbers::e;
            }
            __syncthreads();
        }

        __device__
        void schwefel(double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            transform_osz(sol, D);
            transform_asy(sol, 0.2, D);
            if (tid == 0) {
                sdata[1][0] = sol[0];
                for (int i = 1; i < D; i++) sdata[1][i] = sdata[1][i - 1] + sol[i];
            }
            __syncthreads();
            double sum = 0;
            for (unsigned int i = tid; i < D; i += blockDim.x) sum += sdata[1][i] * sdata[1][i];
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void sphere(const double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            double sum = 0;
            for (unsigned int i = tid; i < D; i += blockDim.x) sum += sol[i] * sol[i];
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }


        __device__
        void rosenbrock(const double sol[], const unsigned int D, double sdata[][1024]) {
            const unsigned int tid = threadIdx.x;
            double r = 0;
            for (size_t j = tid; j < D - 1; j += blockDim.x) {
                double t = ((sol[j] * sol[j]) - sol[j + 1]);
                r += (100.0 * t * t);
                t = (sol[j] - 1.0);
                r += (t * t);
            }
            __syncthreads();
            sdata[1][tid] = r;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f1(double sdata[][1024], const unsigned int D) {
            elliptic(sdata[0], D, sdata);
        }

        __device__
        void f2(double sdata[][1024], const unsigned int D) {
            rastrigin(sdata[0], D, sdata);
        }

        __device__
        void f3(double sdata[][1024], const unsigned int D) {
            ackley(sdata[0], D, sdata);
        }

        __device__
        void f4(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                elliptic(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) sum = sdata[1][0];
            for (unsigned int i = tid; i < D - c; i += blockDim.x) sdata[1][i] = sdata[0][c_permutation[i + c]];
            __syncthreads();
            elliptic(sdata[1], D - c, sdata);
            if (tid == 0) sdata[1][0] += sum;
            __syncthreads();
        }

        __device__
        void f5(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                rastrigin(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) sum = sdata[1][0];
            for (unsigned int i = tid; i < D - c; i += blockDim.x) sdata[1][i] = sdata[0][c_permutation[i + c]];
            __syncthreads();
            rastrigin(sdata[1], D - c, sdata);
            if (tid == 0) sdata[1][0] += sum;
            __syncthreads();
        }

        __device__
        void f6(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                ackley(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) sum = sdata[1][0];
            for (unsigned int i = tid; i < D - c; i += blockDim.x) sdata[1][i] = sdata[0][c_permutation[i + c]];
            __syncthreads();
            ackley(sdata[1], D - c, sdata);
            if (tid == 0) sdata[1][0] += sum;
            __syncthreads();
        }

        __device__
        void f7(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                schwefel(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
            if (tid == 0) sum = sdata[1][0];
            for (unsigned int i = tid; i < D - c; i += blockDim.x) sdata[1][i] = sdata[0][c_permutation[i + c]];
            __syncthreads();
            sphere(sdata[1], D - c, sdata);
            if (tid == 0) sdata[1][0] += sum;
            __syncthreads();
        }

        __device__
        void f8(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                elliptic(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f9(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                rastrigin(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f10(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                ackley(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f11(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVector(sdata[0], sdata[1], c_s[i], c);
                schwefel(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f12(double sdata[][1024], const unsigned int D) {
            rosenbrock(sdata[0], D, sdata);
        }

        __device__
        void f13(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            unsigned int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVectorConform(sdata[0], i, sdata[1], c_s[i], c);
                schwefel(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f14(double sdata[][1024], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            unsigned int c = 0;
            double sum = 0;
            for (unsigned int i = 0; i < c_s_size; i++) {
                rotateVectorConflict(sdata[0], i, sdata[1], c_s[i], c);
                schwefel(sdata[1], c_s[i], sdata);
                if (tid == (i % blockDim.x)) sum += sdata[1][0] * c_w[i];
                __syncthreads();
            }
            sdata[1][tid] = sum;
            __syncthreads();
            if (blockDim.x >= 128) {
                if (tid < 64) sdata[1][tid] += sdata[1][tid + 64];
                __syncthreads();
            }
            if (tid < 32) warpReduce<64>(sdata[1], tid);
            __syncthreads();
        }

        __device__
        void f15(double sdata[][1024], const unsigned int D) {
            schwefel(sdata[0], D, sdata);
        }

        typedef void (*cuda_evaluate_t)(double sdata[][1024], const unsigned int D);

        __device__ constexpr cuda_evaluate_t func[] = {
            nullptr, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15
        };

        __global__
        void cuda_eval(const double x[], double f[], const unsigned int fun, const unsigned int D) {
            __shared__ double sdata[2][1024];
            const unsigned int tid = threadIdx.x;
            const double *sol = x + blockIdx.x * D;
            if (fun == 14)
                for (unsigned int i = tid; i < D; i += blockDim.x) sdata[0][i] = sol[i];
            else
                for (unsigned int i = tid; i < D; i += blockDim.x) {
                    sdata[0][i] = sol[i] - c_optimum[i];
                }
            __syncthreads(); // All threads must store the solution before it is read.
            (func[fun])(sdata, D);
            if (tid == 0) f[blockIdx.x] = sdata[1][0];
            __syncthreads();
        }
    }

    void cec13lsgo::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);
        if (optimum.size() > cec13lsgo_cuda::max_D || permutation.size() > cec13lsgo_cuda::max_D ||
            s.size() > cec13lsgo_cuda::max_s_size || w.size() > cec13lsgo_cuda::max_s_size ||
            ovector_vec.size() > cec13lsgo_cuda::max_s_size) {
            throw std::runtime_error("CEC13LSGO CUDA constants exceed configured limits.");
        }
        for (const auto &v : ovector_vec)
            if (v.size() > cec13lsgo_cuda::max_group_size)
                throw std::runtime_error("CEC13LSGO CUDA offset vectors exceed configured group size.");

        if (cuda_r100.size() <= device_id) cuda_r100.resize(device_id + 1, nullptr);
        if (cuda_r100[device_id] != nullptr) {
            cuda_assert(cudaFree(cuda_r100[device_id]));
            cuda_r100[device_id] = nullptr;
        }

        const auto flat_r25 = flatten_2D_matrix(r25);
        const auto flat_r50 = flatten_2D_matrix(r50);
        const auto flat_r100 = flatten_2D_matrix(r100);
        const auto flat_ovector_vec = flatten_padded_vectors(ovector_vec, cec13lsgo_cuda::max_group_size);
        const double *r100_ptr = nullptr;

        cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_s_size, &s_size, sizeof(s_size)));
        cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_overlap, &overlap, sizeof(overlap)));

        if (!optimum.empty())
            cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_optimum, optimum.data(), sizeof(double) * optimum.size()));
        if (!permutation.empty())
            cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_permutation, permutation.data(),
                                           sizeof(int) * permutation.size()));
        if (!flat_r25.empty())
            cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_r25, flat_r25.data(), sizeof(double) * flat_r25.size()));
        if (!flat_r50.empty())
            cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_r50, flat_r50.data(), sizeof(double) * flat_r50.size()));
        if (!s.empty()) cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_s, s.data(), sizeof(int) * s.size()));
        if (!w.empty()) cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_w, w.data(), sizeof(double) * w.size()));
        if (!flat_ovector_vec.empty()) {
            cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_ovector_vec, flat_ovector_vec.data(),
                                           sizeof(double) * flat_ovector_vec.size()));
        }

        if (!flat_r100.empty()) {
            cuda_assert(cudaMalloc(&cuda_r100[device_id], sizeof(double) * flat_r100.size()));
            cuda_assert(cudaMemcpy(cuda_r100[device_id], flat_r100.data(), sizeof(double) * flat_r100.size(),
                                   cudaMemcpyHostToDevice));
            r100_ptr = cuda_r100[device_id];
        }
        cuda_assert(cudaMemcpyToSymbol(cec13lsgo_cuda::c_r100, &r100_ptr, sizeof(r100_ptr)));
    }

    void cec13lsgo::cuda_evaluate(const double *d_x, double *d_f, const size_t n, cudaStream_t stream) const {
        if (n == 0) return;
        unsigned int threads = 128;
        switch (get_gpu_mode()) {
            case gpu_mode_t::thread:
                threads = 1;
                break;
            case gpu_mode_t::warp:
                threads = 32;
                break;
            case gpu_mode_t::block:
                threads = 128;
                break;
            default: throw std::invalid_argument("Invalid GPU evaluation mode");
        }
        cec13lsgo_cuda::cuda_eval<<<n, threads, 0, stream>>>(d_x, d_f, fun,get_D());
    }
}
