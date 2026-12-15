/**
 * @file        cec19.cu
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

#include "cec19.hpp"

namespace ssce::rpsobc::problem {
    namespace cec19cuda {
        constexpr unsigned int max_D = 18;

        __constant__ double c_shift[max_D];
        __constant__ const double *c_rotate = nullptr;
        __constant__ double chebyshev_v;
        __constant__ double hilbert_v[100];

        template<unsigned int size>
        __device__ void warpReduce(volatile double *data, const unsigned int tid) {
            if (size >= 64 && tid + 32 < blockDim.x)
                data[tid] = data[tid] + data[tid + 32];
            if (size >= 32 && tid + 16 < blockDim.x)
                data[tid] = data[tid] + data[tid + 16];
            if (size >= 16 && tid + 8 < blockDim.x)
                data[tid] = data[tid] + data[tid + 8];
            if (size >= 8 && tid + 4 < blockDim.x)
                data[tid] = data[tid] + data[tid + 4];
            if (size >= 4 && tid + 2 < blockDim.x)
                data[tid] = data[tid] + data[tid + 2];
            if (size >= 2 && tid + 1 < blockDim.x)
                data[tid] = data[tid] + data[tid + 1];
        }

        __device__ void sum(double data[]) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && tid + s < blockDim.x)
                    data[tid] += data[tid + s];
                __syncthreads();
            }
        }

        template<size_t cf>
        __device__ void shift(const double x[], double y[], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                y[i] = x[i] - c_shift[cf * D + i];
            __syncthreads();
        }

        template<size_t cf>
        __device__ void rotate(const double x[], double y[], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                y[i] = 0;
                for (unsigned int j = 0; j < D; j++)
                    y[i] += x[j] * c_rotate[cf * D * D + i * D + j];
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void shift_rotate(const double x[], double y[], double z[], const unsigned int D,
                                     const double scale) {
            const unsigned int tid = threadIdx.x;
            if (fs) {
                if (fr) {
                    shift<cf>(x, y, D);
                    for (unsigned int i = tid; i < D; i += blockDim.x)
                        z[i] = y[i] * scale;
                    __syncthreads();
                    rotate<cf>(z, y, D);
                } else {
                    shift<cf>(x, y, D);
                    for (unsigned int i = tid; i < D; i += blockDim.x)
                        y[i] = y[i] * scale;
                    __syncthreads();
                }
            } else {
                if (fr) {
                    for (unsigned int i = tid; i < D; i += blockDim.x)
                        z[i] = x[i] * scale;
                    __syncthreads();
                    rotate<cf>(z, y, D);
                } else {
                    for (unsigned int i = tid; i < D; i += blockDim.x)
                        y[i] = x[i] * scale;
                    __syncthreads();
                }
            }
        }

        __device__ void chebyshev(const double *x, double f[], const unsigned int D, double shr[][128]) {
            const size_t sample = 32 * D;
            const unsigned int tid = threadIdx.x;
            double px;
            const double dy = 2.0 / static_cast<double>(sample);
            shr[0][tid] = 0;
            for (size_t i = tid; i <= sample; i += blockDim.x) {
                px = x[0];
                for (size_t j = 1; j < D; j++) {
                    px = (-1 + static_cast<double>(i) * dy) * px + x[j];
                }
                if (px < -1 || px > 1) {
                    shr[0][tid] += (1. - std::fabs(px)) * (1. - std::fabs(px));
                }
            }
            for (unsigned int i = tid; i < 2; i += blockDim.x) {
                px = x[0];
                for (size_t j = 1; j < D; j++)
                    px = 1.2 * px + x[j];
                if (px < chebyshev_v) {
                    shr[0][tid] += px * px;
                }
            }
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[0][0];
        }

        __device__ void hilbert(const double *x, double f[], const unsigned int D, double shr[][128]) {
            const auto b = static_cast<size_t>(std::sqrt(D));
            const unsigned int tid = threadIdx.x;
            shr[0][tid] = 0.0;
            for (size_t row = tid; row < b; row += blockDim.x) {
                double row_sum = 0.0;
                for (size_t k = 0; k < b; k++) {
                    shr[1][row * 10 + k] = 0;
                    for (size_t i = 0; i < b; i++)
                        shr[1][row * 10 + k] += hilbert_v[row * 10 + i] * x[k + b * i];
                }
                for (size_t k = 0; k < b; k++) {
                    if (row == k)
                        row_sum += std::fabs(shr[1][row * 10 + k] - 1);
                    else
                        row_sum += std::fabs(shr[1][row * 10 + k]);
                }
                shr[0][tid] += row_sum;
            }
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[0][0];
        }

        __device__ void lennard_jones(const double *x, double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t k = D / 3;
            shr[0][tid] = 0.0;
            for (size_t i = tid; i + 1 < k; i += blockDim.x) {
                for (size_t j = i + 1; j < k; j++) {
                    const size_t a = 3 * i;
                    const size_t b = 3 * j;
                    const double xd = x[a] - x[b];
                    const double yd = x[a + 1] - x[b + 1];
                    const double zd = x[a + 2] - x[b + 2];
                    const double ed = xd * xd + yd * yd + zd * zd;
                    if (const double ud = ed * ed * ed; ud > 1.0e-10)
                        shr[0][tid] += (1.0 / ud - 2.0) / ud;
                    else
                        shr[0][tid] += 1.0e20;
                }
            }
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[0][0] + 12.7120622568;
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void rastrigin(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5.12 / 100);
            double sum_local = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                sum_local += shr[0][i] * shr[0][i] - 10 * std::cos(2 * std::numbers::pi * shr[0][i]) + 10;
            shr[1][tid] = sum_local;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void griewank(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 6);
            double sum_local = 0.0;
            double prod_local = 1.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                sum_local += shr[0][i] * shr[0][i];
                prod_local *= std::cos(shr[0][i] / std::sqrt(1.0 + i));
            }
            shr[1][tid] = sum_local;
            shr[0][tid] = prod_local;
            __syncthreads();
            sum(shr[1]);
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s)
                    shr[0][tid] *= shr[0][tid + s];
                __syncthreads();
            }
            __syncthreads();
            if (tid == 0) f[blockIdx.x] = 2 + shr[1][0] / 4000 - shr[0][0];
            __syncthreads();
        }

        constexpr std::array<std::array<double, 2>, 21> weierstrass_data() {
            std::array<std::array<double, 2>, 21> arr{};
            for (size_t j = 0; j <= 20; j++) {
                arr[j][0] = cec19util::fast_pow(0.5, j);
                arr[j][1] = 2 * std::numbers::pi * cec19util::fast_pow(3, j);
            }
            return arr;
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void weierstrass(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr std::array<std::array<double, 2>, 21> dataw = weierstrass_data();
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 0.5 / 100.0);
            double sum_local = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                for (size_t j = 0; j <= 20; j++)
                    sum_local += dataw[j][0] * std::cos(dataw[j][1] * (shr[0][i] + 0.5));
            }
            shr[1][tid] = sum_local;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[1][0] - D * (-1.99999904632568359375);
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void schwefel(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 10);
            double sum_local = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                double value = shr[0][i] + 4.209687462275036e+002;
                if (value > 500) {
                    sum_local += -(500.0 - std::fmod(value, 500)) * std::sin(std::sqrt(500.0 - std::fmod(value, 500)));
                    const double tmp = (value - 500.0) / 100;
                    sum_local += tmp * tmp / D;
                } else if (value < -500) {
                    sum_local += -(-500.0 + std::fmod(std::fabs(value), 500)) *
                            std::sin(std::sqrt(500.0 - std::fmod(std::fabs(value), 500)));
                    const double tmp = (value + 500) / 100;
                    sum_local += tmp * tmp / D;
                } else {
                    sum_local += -value * std::sin(std::sqrt(std::fabs(value)));
                }
            }
            shr[1][tid] = sum_local;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[1][0] + 4.189828872724338e+2 * D;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void escaffer6(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            double sum_local = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const unsigned int j = (i + 1) % D;
                double tmp1 = std::sin(std::sqrt(shr[1][i] * shr[1][i] + shr[1][j] * shr[1][j]));
                tmp1 = tmp1 * tmp1;
                const double tmp2 = 1.0 + 0.001 * (shr[1][i] * shr[1][i] + shr[1][j] * shr[1][j]);
                sum_local += 0.5 + (tmp1 - 0.5) / (tmp2 * tmp2);
            }
            shr[0][tid] = sum_local;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = 1 + shr[0][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void happycat(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5 / 100.0);
            double sum_local = 0.0;
            double sq_local = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const double value = shr[0][i] - 1.0;
                sum_local += value;
                sq_local += value * value;
            }
            shr[0][tid] = sum_local;
            shr[1][tid] = sq_local;
            __syncthreads();
            sum(shr[0]);
            sum(shr[1]);
            if (tid == 0)
                f[blockIdx.x] = 1 + std::pow(std::fabs(shr[1][0] - D), 2 / 8.0) + (0.5 * shr[1][0] + shr[0][0]) / D +
                                0.5;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__ void ackley(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double sum_sq = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                sum_sq += shr[0][i] * shr[0][i];
            shr[1][tid] = sum_sq;
            __syncthreads();
            sum(shr[1]);
            double sum_cos = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                sum_cos += std::cos(2 * std::numbers::pi * shr[0][i]);
            shr[0][tid] = sum_cos;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) {
                shr[1][0] = -0.2 * std::sqrt(shr[1][0] / D);
                shr[0][0] /= D;
                f[blockIdx.x] = 1 + std::numbers::e - 20 * std::exp(shr[1][0]) - std::exp(shr[0][0]) + 20;
            }
            __syncthreads();
        }

        typedef void (*cuda_evaluate_t)(const double *x, double f[], const unsigned int D, double shr[][128]);

        const __device__ cuda_evaluate_t func[] = {
            chebyshev,
            hilbert,
            lennard_jones,
            rastrigin<0, true, true>,
            griewank<0, true, true>,
            weierstrass<0, true, true>,
            schwefel<0, true, true>,
            escaffer6<0, true, true>,
            happycat<0, true, true>,
            ackley<0, true, true>
        };

        __global__ void evaluate(const double x[], double f[], const unsigned int fun, const unsigned int D) {
            __shared__ double s[128], shr[5][128];
            const unsigned int tid = threadIdx.x;
            if (tid < D) {
                for (unsigned int i = tid; i < D; i += blockDim.x)
                    s[i] = x[D * blockIdx.x + i];
            }
            __syncthreads();
            (*func[fun - 1])(s, f, D, shr);
        }
    } // namespace cec19cuda

    void cec19::cuda_evaluate(const double *d_x, double *d_f, const size_t n, cudaStream_t stream) const {
        if (n == 0) return;
        size_t threads = 128;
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
        cec19cuda::evaluate<<<n,threads,0,stream>>>(d_x, d_f, fun, get_D());
    }

    void cec19::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);

        if (cuda_rotate.size() <= device_id) cuda_rotate.resize(device_id + 1, nullptr);

        if (cuda_rotate[device_id] != nullptr) {
            cuda_assert(cudaFree(cuda_rotate[device_id]));
            cuda_rotate[device_id] = nullptr;
        }

        const auto flat_rotate = flatten_3D_matrix(rotate_m);

        if (!flat_rotate.empty()) {
            cuda_assert(cudaMalloc(&cuda_rotate[device_id], sizeof(double) * flat_rotate.size()));
            cuda_assert(cudaMemcpy(cuda_rotate[device_id], flat_rotate.data(), sizeof(double) * flat_rotate.size(),
                cudaMemcpyHostToDevice));
            cuda_assert(cudaMemcpyToSymbol(cec19cuda::c_rotate, &cuda_rotate[device_id], sizeof(cec19cuda::c_rotate)));
        }

        if (!oshift.empty() && !oshift[0].empty()) {
            cuda_assert(cudaMemcpyToSymbol(cec19cuda::c_shift, oshift[0].data(), sizeof(double) * oshift[0].size()));
        }

        cuda_assert(cudaMemcpyToSymbol(cec19cuda::chebyshev_v, &chebyshev_v, sizeof(double)));
        cuda_assert(cudaMemcpyToSymbol(cec19cuda::hilbert_v, &hilbert_v, sizeof(double)*100));
    }
} // namespace ssce::rpsobc::problem
