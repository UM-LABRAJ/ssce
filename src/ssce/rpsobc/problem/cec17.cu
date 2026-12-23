/**
 * @file        cec17.cu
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


#include "cec17.hpp"
#include <numbers>

namespace ssce::rpsobc::problem {
    namespace cec17cuda {
        constexpr unsigned int max_D = 100;
        constexpr unsigned int max_cf = 10;

        __constant__ double c_shift[max_cf * max_D];
        __constant__ const double *c_rotate = nullptr;
        __constant__ const uint *c_shuffle = nullptr;

        template<unsigned int size>
        __device__ void warpReduce(volatile double *data, unsigned int tid) {
            if (size >= 64 && tid + 32 < blockDim.x) data[tid] = data[tid] + data[tid + 32];
            if (size >= 32 && tid + 16 < blockDim.x) data[tid] = data[tid] + data[tid + 16];
            if (size >= 16 && tid + 8 < blockDim.x) data[tid] = data[tid] + data[tid + 8];
            if (size >= 8 && tid + 4 < blockDim.x) data[tid] = data[tid] + data[tid + 4];
            if (size >= 4 && tid + 2 < blockDim.x) data[tid] = data[tid] + data[tid + 2];
            if (size >= 2 && tid + 1 < blockDim.x) data[tid] = data[tid] + data[tid + 1];
        }

        __device__ void sum(double data[]) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && tid + s < blockDim.x) data[tid] += data[tid + s];
                __syncthreads();
            }
        }

        template<size_t cf>
        __device__
        inline void shift(const double x[], double y[], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int i = tid; i < D; i += blockDim.x) y[i] = x[i] - c_shift[cf * D + i];
            __syncthreads();
        }

        template<size_t cf>
        __device__
        inline void rotate(const double x[], double y[], const unsigned int D) {
            const unsigned int tid = threadIdx.x;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                y[i] = 0;
                for (unsigned int j = 0; j < D; j++) y[i] += x[j] * c_rotate[cf * D * D + i * D + j];
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void shift_rotate(const double x[], double y[], double z[], const unsigned int D, const double scale) {
            const unsigned int tid = threadIdx.x;
            if (fs) {
                if (fr) {
                    shift<cf>(x, y, D);
                    for (unsigned int i = tid; i < D; i += blockDim.x) z[i] = y[i] * scale;
                    __syncthreads();
                    rotate<cf>(z, y, D);
                } else {
                    shift<cf>(x, y, D);
                    for (unsigned int i = tid; i < D; i += blockDim.x) y[i] = y[i] * scale;
                    __syncthreads();
                }
            } else {
                if (fr) {
                    for (unsigned int i = tid; i < D; i += blockDim.x) z[i] = x[i] * scale;
                    __syncthreads();
                    rotate<cf>(z, y, D);
                } else {
                    for (unsigned int i = tid; i < D; i += blockDim.x) y[i] = x[i] * scale;
                    __syncthreads();
                }
            }
        }

        __device__
        inline double fast_pow(const double x, const unsigned int p) {
            double res = 1;
            for (size_t i = 0; i != p; i++) res *= x;
            return res;
        }

        __device__
        void composition(const double x[], double f[], const double delta[], const double bias[], double fit[],
                         const unsigned int D, const unsigned int n,
                         double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shr[3][0] = shr[3][1] = 0;
            for (unsigned int i = tid; i < n; i += blockDim.x) fit[i] += bias[i];
            for (unsigned int i = 0; i < n; i++) {
                double distance = 0.0;
                for (unsigned int j = tid; j < D; j += blockDim.x) {
                    const double delta = x[j] - c_shift[i * D + j];
                    distance += delta * delta;
                }
                shr[0][tid] = distance;
                __syncthreads();
                sum(shr[0]);
                if (tid == 0) {
                    if (shr[0][0] != 0)
                        shr[2][i] = std::sqrt(1.0 / shr[0][0]) * std::exp(-shr[0][0] / 2.0 / D / (delta[i] * delta[i]));
                    else shr[2][i] = std::numeric_limits<double>::max();
                    shr[3][1] += shr[2][i];
                    if (shr[2][i] > shr[3][0]) shr[3][0] = shr[2][i];
                }
                __syncthreads();
            }

            if (shr[3][0] == 0) {
                for (unsigned int i = tid; i < n; i += blockDim.x) shr[2][i] = 1;
                shr[3][1] = n;
            }
            __syncthreads();
            for (unsigned int i = tid; i < n; i += blockDim.x) shr[1][i] = shr[2][i] / shr[3][1] * fit[i];
            __syncthreads();
            if (tid == 0) {
                double fitness = 0;
                for (unsigned int i = 0; i < n; i++) fitness += shr[1][i];
                f[blockIdx.x] = fitness;
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void sum_diff_pow(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) acc += fast_pow(std::fabs(shr[0][i]), i + 1);
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void zakharov(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double sum1 = 0.0;
            double sum2 = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                sum1 += shr[0][i] * shr[0][i];
                sum2 += 0.5 * (i + 1) * shr[0][i];
            }
            shr[1][tid] = sum1;
            shr[2][tid] = sum2;
            __syncthreads();
            sum(shr[1]);
            sum(shr[2]);
            if (tid == 0) {
                shr[2][0] *= shr[2][0];
                f[blockIdx.x] = shr[1][0] + shr[2][0] + shr[2][0] * shr[2][0];
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void schaffer_F7(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double acc = 0.0;
            for (unsigned int i = tid; i + 1 < D; i += blockDim.x) {
                const double zz = std::sqrt(shr[0][i] * shr[0][i] + shr[0][i + 1] * shr[0][i + 1]);
                const double tmp = std::sin(50.0 * std::pow(zz, 0.2));
                acc += std::sqrt(zz) + std::sqrt(zz) * tmp * tmp;
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0] * shr[1][0] / (D - 1) / (D - 1);
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void bi_rastrigin(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const double s = 1 - 1 / (2.0 * std::sqrt(D + 20) - 8.2), mu0 = 2.5, d = 1.0;
            const double mu1 = -std::sqrt((mu0 * mu0 - d) / s);
            shift_rotate<cf, fs, false>(x, shr[0], shr[1], D, 10 / 100.0);
            double sum_mu0 = 0.0;
            double sum_mu1 = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                double value = 2 * shr[0][i];
                if (c_shift[cf * D + i] < 0) value *= -1;
                shr[1][i] = value;
                sum_mu0 += value * value;
                const double tmp2 = value + mu0 - mu1;
                sum_mu1 += tmp2 * tmp2;
            }
            shr[2][tid] = sum_mu0;
            shr[3][tid] = sum_mu1;
            __syncthreads();
            sum(shr[2]);
            sum(shr[3]);
            if (tid == 0) shr[3][0] = shr[3][0] * s + d * D;
            if (fr) rotate<cf>(shr[1], shr[0], D);
            else {
                for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][i];
                __syncthreads();
            }
            double cos_sum = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) cos_sum += std::cos(2.0 * std::numbers::pi * shr[0][i]);
            shr[0][tid] = cos_sum;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) {
                double m = (shr[2][0] < shr[3][0]) ? shr[2][0] : shr[3][0];
                f[blockIdx.x] = m + 10.0 * (D - shr[0][0]);
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void step_rastrigin(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[2], D, 5.12 / 100);
            __syncthreads();
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                acc += shr[1][i] * shr[1][i] - 10.0 * std::cos(2.0 * std::numbers::pi * shr[1][i]) + 10;
            }
            shr[2][tid] = acc;
            __syncthreads();
            sum(shr[2]);
            if (tid == 0) f[blockIdx.x] = shr[2][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void levy(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[1][i] = 1 + (shr[0][i] - 1) / 4.0;
            __syncthreads();
            if (tid == 0) {
                shr[2][0] = std::sin(std::numbers::pi * shr[1][0]);
                shr[2][0] *= shr[2][0];
                shr[2][1] = shr[1][D - 1] - 1;
                shr[2][2] = std::sin(2 * std::numbers::pi * shr[1][D - 1]);
                shr[2][2] = shr[2][1] * shr[2][1] * (1 + shr[2][2] * shr[2][2]);
            }
            double acc = 0.0;
            for (unsigned int i = tid; i + 1 < D; i += blockDim.x) {
                const double t1 = (shr[1][i] - 1) * (shr[1][i] - 1);
                const double t2 = std::sin(std::numbers::pi * shr[1][i] + 1);
                acc += t1 * (1 + 10 * t2 * t2);
            }
            shr[0][tid] = acc;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = shr[0][0] + shr[2][0] + shr[2][2];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void bent_cigar(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const double factor = i == 0 ? 1.0 : 1.0e6;
                acc += factor * shr[0][i] * shr[0][i];
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void rosenbrock(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 2.048 / 100);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[0][i] + 1;
            __syncthreads();
            double acc = 0.0;
            for (unsigned int i = tid; i + 1 < D; i += blockDim.x) {
                double tmp1 = shr[0][i] * shr[0][i] - shr[0][i + 1];
                double tmp2 = shr[0][i] - 1;
                acc += 100 * tmp1 * tmp1 + tmp2 * tmp2;
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void rastrigin(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5.12 / 100);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                acc += shr[0][i] * shr[0][i] - 10 * std::cos(2 * std::numbers::pi * shr[0][i]) + 10;
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void schwefel(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 10);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                double value = shr[0][i] + 4.209687462275036e+002;
                if (value > 500) {
                    acc += -(500.0 - std::fmod(value, 500)) * std::sin(std::sqrt(500.0 - std::fmod(value, 500)));
                    const double tmp = (value - 500.0) / 100;
                    acc += tmp * tmp / D;
                } else if (value < -500) {
                    acc += -(-500.0 + std::fmod(std::fabs(value), 500)) *
                            std::sin(std::sqrt(500.0 - std::fmod(std::fabs(value), 500)));
                    const double tmp = (value + 500) / 100;
                    acc += tmp * tmp / D;
                } else {
                    acc += -value * std::sin(std::sqrt(std::fabs(value)));
                }
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0] + 4.189828872724338e+2 * D;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void ellipsoidal(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x)
                acc += std::pow(10, 6.0 * i / (D - 1)) * shr[0][i] * shr[0][i];
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void ackley(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double sum1 = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) sum1 += shr[0][i] * shr[0][i];
            shr[1][tid] = sum1;
            __syncthreads();
            sum(shr[1]);
            double sum2 = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) sum2 += std::cos(2 * std::numbers::pi * shr[0][i]);
            shr[0][tid] = sum2;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) {
                shr[1][0] = -0.2 * std::sqrt(shr[1][0] / D);
                shr[0][0] /= D;
                f[blockIdx.x] = std::numbers::e - 20 * std::exp(shr[1][0]) - std::exp(shr[0][0]) + 20;
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hgbat(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5 / 100.0);
            double acc = 0.0;
            double sq_sum = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const double value = shr[0][i] - 1;
                acc += value;
                sq_sum += value * value;
            }
            shr[0][tid] = acc;
            shr[1][tid] = sq_sum;
            __syncthreads();
            sum(shr[0]);
            sum(shr[1]);
            if (tid == 0)
                f[blockIdx.x] =
                        std::pow(std::fabs(shr[1][0] * shr[1][0] - shr[0][0] * shr[0][0]), 2 / 4.0) +
                        (0.5 * shr[1][0] + shr[0][0]) / D + 0.5;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void escaffer6(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const unsigned int j = (i + 1) % D;
                double tmp1 = std::sin(std::sqrt(shr[1][i] * shr[1][i] + shr[1][j] * shr[1][j]));
                tmp1 = tmp1 * tmp1;
                double tmp2 = 1.0 + 0.001 * (shr[1][i] * shr[1][i] + shr[1][j] * shr[1][j]);
                acc += 0.5 + (tmp1 - 0.5) / (tmp2 * tmp2);
            }
            shr[0][tid] = acc;
            __syncthreads();
            sum(shr[0]);
            if (tid == 0) f[blockIdx.x] = shr[0][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void katsuura(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const double tmp3 = std::pow(D, 1.2);
            double tmp1;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5 / 100.0);
            double prod = 1.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                double temp = 0;
                for (size_t j = 1; j <= 32; j++) {
                    tmp1 = fast_pow(2.0, j);
                    const double tmp2 = tmp1 * shr[0][i];
                    temp += std::fabs(tmp2 - std::floor(tmp2 + 0.5)) / tmp1;
                }
                prod *= std::pow(1.0 + (i + 1) * temp, 10 / tmp3);
            }
            shr[1][tid] = prod;
            __syncthreads();
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && tid + s < blockDim.x) shr[1][tid] *= shr[1][tid + s];
                __syncthreads();
            }
            __syncthreads();
            if (tid == 0) {
                tmp1 = 10.0 / D / D;
                f[blockIdx.x] = shr[1][0] * tmp1 - tmp1;
            }
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void grie_rosen(const double x[], double f[], const unsigned int D, double shr[][128]) {
            double temp, tmp1, tmp2;
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5 / 100.0);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] += 1;
            __syncthreads();
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const unsigned int j = (i + 1) % D;
                tmp1 = shr[0][i] * shr[0][i] - shr[0][j];
                tmp2 = shr[0][i] - 1;
                temp = 100 * tmp1 * tmp1 + tmp2 * tmp2;
                acc += (temp * temp) / 4000 - std::cos(temp) + 1;
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void discus(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 1.0);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const double factor = i == 0 ? 1.0e6 : 1.0;
                acc += factor * shr[0][i] * shr[0][i];
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0];
            __syncthreads();
        }

        constexpr std::array<std::array<double, 2>, 21> weierstrass_data() {
            std::array<std::array<double, 2>, 21> arr{};
            for (size_t j = 0; j <= 20; j++) {
                arr[j][0] = cec17util::fast_pow(0.5, j);
                arr[j][1] = 2 * std::numbers::pi * cec17util::fast_pow(3, j);
            }
            return arr;
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void weierstrass(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr std::array<std::array<double, 2>, 21> dataw = weierstrass_data();
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 0.5 / 100.0);
            double acc = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                for (size_t j = 0; j <= 20; j++) acc += dataw[j][0] * std::cos(dataw[j][1] * (shr[0][i] + 0.5));
            }
            shr[1][tid] = acc;
            __syncthreads();
            sum(shr[1]);
            if (tid == 0) f[blockIdx.x] = shr[1][0] - D * (-1.99999904632568359375);
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void griewank(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 6);
            double acc = 0.0;
            double prod = 1.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                acc += shr[0][i] * shr[0][i];
                prod *= std::cos(shr[0][i] / std::sqrt(1.0 + i));
            }
            shr[1][tid] = acc;
            shr[0][tid] = prod;
            __syncthreads();
            sum(shr[1]);
            for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && tid + s < blockDim.x) shr[0][tid] *= shr[0][tid + s];
                __syncthreads();
            }
            __syncthreads();
            if (tid == 0) f[blockIdx.x] = 1 + shr[1][0] / 4000 - shr[0][0];
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void happycat(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            shift_rotate<cf, fs, fr>(x, shr[0], shr[1], D, 5 / 100.0);
            double acc = 0.0;
            double sq_sum = 0.0;
            for (unsigned int i = tid; i < D; i += blockDim.x) {
                const double value = shr[0][i] - 1;
                acc += value;
                sq_sum += value * value;
            }
            shr[0][tid] = acc;
            shr[1][tid] = sq_sum;
            __syncthreads();
            sum(shr[0]);
            sum(shr[1]);
            if (tid == 0)
                f[blockIdx.x] = std::pow(std::fabs(shr[1][0] - D), 2 / 8.0) + (0.5 * shr[1][0] + shr[0][0]) / D + 0.5;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid1(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            const size_t offset2 = std::ceil(0.4 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            zakharov<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            rosenbrock<cf, false, false>(&shr[0][offset1], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][offset1 + offset2], f, D - (offset1 + offset2), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid2(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.3 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            ellipsoidal<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            schwefel<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            bent_cigar<cf, false, false>(&shr[0][2 * offset1], f, D - (2 * offset1), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid3(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.3 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            bent_cigar<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            rosenbrock<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            bi_rastrigin<cf, false, false>(&shr[0][2 * offset1], f, D - (2 * offset1), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid4(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            ellipsoidal<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            ackley<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            schaffer_F7<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][3 * offset1], f, D - (3 * offset1), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid5(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            const size_t offset2 = std::ceil(0.3 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            bent_cigar<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            hgbat<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][2 * offset1], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rosenbrock<cf, false, false>(&shr[0][2 * offset1 + offset2], f, D - (2 * offset1 + offset2), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid6(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            const size_t offset2 = std::ceil(0.3 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            escaffer6<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            hgbat<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rosenbrock<cf, false, false>(&shr[0][2 * offset1], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            schwefel<cf, false, false>(&shr[0][2 * offset1 + offset2], f, D - (2 * offset1 + offset2), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid7(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.1 * D);
            const size_t offset2 = std::ceil(0.2 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            katsuura<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            ackley<cf, false, false>(&shr[0][offset1], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            grie_rosen<cf, false, false>(&shr[0][offset1 + offset2], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            schwefel<cf, false, false>(&shr[0][offset1 + 2 * offset2], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][offset1 + 3 * offset2], f, D - (offset1 + 3 * offset2), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid8(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            ellipsoidal<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            ackley<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][2 * offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            hgbat<cf, false, false>(&shr[0][3 * offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            discus<cf, false, false>(&shr[0][4 * offset1], f, D - (4 * offset1), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid9(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.2 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            bent_cigar<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            grie_rosen<cf, false, false>(&shr[0][2 * offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            weierstrass<cf, false, false>(&shr[0][3 * offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            escaffer6<cf, false, false>(&shr[0][4 * offset1], f, D - (4 * offset1), &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<size_t cf, bool fs, bool fr>
        __device__
        void hybrid10(const double x[], double f[], const unsigned int D, double shr[][128]) {
            const unsigned int tid = threadIdx.x;
            const size_t offset1 = std::ceil(0.1 * D);
            const size_t offset2 = std::ceil(0.2 * D);
            double sum = 0;
            shift_rotate<cf, fs, fr>(x, shr[1], shr[0], D, 1);
            for (unsigned int i = tid; i < D; i += blockDim.x) shr[0][i] = shr[1][c_shuffle[cf * D + i] - 1];
            __syncthreads();
            hgbat<cf, false, false>(&shr[0][0], f, offset1, &shr[1]);
            if (tid == 0) sum = f[blockIdx.x];
            katsuura<cf, false, false>(&shr[0][offset1], f, offset1, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            ackley<cf, false, false>(&shr[0][2 * offset1], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            rastrigin<cf, false, false>(&shr[0][2 * offset1 + offset2], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            schwefel<cf, false, false>(&shr[0][2 * offset1 + 2 * offset2], f, offset2, &shr[1]);
            if (tid == 0) sum += f[blockIdx.x];
            schaffer_F7<cf, false, false>(&shr[0][0], f, offset2, &shr[1]);
            if (tid == 0) f[blockIdx.x] += sum;
            __syncthreads();
        }

        template<bool fr>
        __device__
        void composite1(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 3;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30};
            constexpr double bias[n] = {0, 100, 200};
            rosenbrock<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x];
            ellipsoidal<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] / 1e6;
            rastrigin<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite2(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 3;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30};
            constexpr double bias[n] = {0, 100, 200};
            rastrigin<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x];
            griewank<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] * 10;
            schwefel<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite3(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 4;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30, 40};
            constexpr double bias[n] = {0, 100, 200, 300};
            rosenbrock<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x];
            ackley<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] * 10;
            schwefel<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x];
            rastrigin<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite4(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 4;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30, 40};
            constexpr double bias[n] = {0, 100, 200, 300};
            ackley<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x] * 10;
            ellipsoidal<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] / 1e+6;
            griewank<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x] * 10;
            rastrigin<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite5(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 5;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30, 40, 50};
            constexpr double bias[n] = {0, 100, 200, 300, 400};
            rastrigin<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x] * 10;
            happycat<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x];
            ackley<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x] * 10;
            discus<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x] / 1e+6;
            rosenbrock<4, true, fr>(x, f, D, shr);
            fs[4] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite6(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 5;
            double fs[n];
            constexpr double delta[n] = {10, 20, 20, 30, 40};
            constexpr double bias[n] = {0, 100, 200, 300, 400};
            escaffer6<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x] / 2e+3;
            schwefel<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x];
            griewank<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x] * 10;
            rosenbrock<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x];
            rastrigin<4, true, fr>(x, f, D, shr);
            fs[4] = f[blockIdx.x] * 10;
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite7(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 6;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30, 40, 50, 60};
            constexpr double bias[n] = {0, 100, 200, 300, 400, 500};
            hgbat<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x] * 10;
            rastrigin<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] * 10;
            schwefel<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x] * 10 / 4;
            bent_cigar<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x] / 1e+26;
            ellipsoidal<4, true, fr>(x, f, D, shr);
            fs[4] = f[blockIdx.x] / 1e+6;
            escaffer6<5, true, fr>(x, f, D, shr);
            fs[5] = f[blockIdx.x] / 2e+3;
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite8(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 6;
            double fs[n];
            constexpr double delta[n] = {10, 20, 30, 40, 50, 60};
            constexpr double bias[n] = {0, 100, 200, 300, 400, 500};
            ackley<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x] * 10;
            griewank<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x] * 10;
            discus<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x] / 1e+6;
            rosenbrock<3, true, fr>(x, f, D, shr);
            fs[3] = f[blockIdx.x];
            happycat<4, true, fr>(x, f, D, shr);
            fs[4] = f[blockIdx.x];
            escaffer6<5, true, fr>(x, f, D, shr);
            fs[5] = f[blockIdx.x] / 2e+3;
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite9(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 3;
            double fs[n];
            constexpr double delta[n] = {10, 30, 50};
            constexpr double bias[n] = {0, 100, 200};
            hybrid5<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x];
            hybrid6<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x];
            hybrid7<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        template<bool fr>
        __device__
        void composite10(const double x[], double f[], const unsigned int D, double shr[][128]) {
            constexpr unsigned int n = 3;
            double fs[n];
            constexpr double delta[n] = {10, 30, 50};
            constexpr double bias[n] = {0, 100, 200};
            hybrid5<0, true, fr>(x, f, D, shr);
            fs[0] = f[blockIdx.x];
            hybrid8<1, true, fr>(x, f, D, shr);
            fs[1] = f[blockIdx.x];
            hybrid9<2, true, fr>(x, f, D, shr);
            fs[2] = f[blockIdx.x];
            composition(x, f, delta, bias, fs, D, n, shr);
        }

        typedef void (*cuda_evaluate_t)(const double *x, double f[], unsigned int D, double shr[][128]);

        const __device__ cuda_evaluate_t func[] = {
            bent_cigar<0, true, true>, sum_diff_pow<0, true, true>, zakharov<0, true, true>,
            rosenbrock<0, true, true>, rastrigin<0, true, true>, schaffer_F7<0, true, false>,
            bi_rastrigin<0, true, true>, step_rastrigin<0, true, true>, levy<0, true, true>,
            schwefel<0, true, true>, hybrid1<0, true, true>, hybrid2<0, true, true>, hybrid3<0, true, true>,
            hybrid4<0, true, true>, hybrid5<0, true, true>, hybrid6<0, true, true>, hybrid7<0, true, true>,
            hybrid8<0, true, true>, hybrid9<0, true, true>, hybrid10<0, true, true>, composite1<true>,
            composite2<true>, composite3<true>, composite4<true>, composite5<true>, composite6<true>,
            composite7<true>, composite8<true>, composite9<true>, composite10<true>
        };

        __global__
        void evaluate(const double x[], double f[], const unsigned int fun, const unsigned int D) {
            __shared__ double s[128], shr[5][128];
            const unsigned int tid = threadIdx.x;
            for (unsigned int i = tid; i < D; i += blockDim.x) s[i] = x[D * blockIdx.x + i];
            __syncthreads();
            (*func[fun - 1])(s, f, D, shr);
            if (tid == 0) f[blockIdx.x] += fun * 100.0;
        }
    }

    void cec17::cuda_init(const size_t device_id) {
        problem::cuda_init(device_id);

        if (cuda_rotate.size() <= device_id) cuda_rotate.resize(device_id + 1, nullptr);
        if (cuda_shuffle.size() <= device_id) cuda_shuffle.resize(device_id + 1, nullptr);

        if (cuda_rotate[device_id] != nullptr) {
            cuda_assert(cudaFree(cuda_rotate[device_id]));
            cuda_rotate[device_id] = nullptr;
        }

        if (cuda_shuffle[device_id] != nullptr) {
            cuda_assert(cudaFree(cuda_shuffle[device_id]));
            cuda_shuffle[device_id] = nullptr;
        }

        const auto flat_shift = flatten_2D_matrix(oshift);
        const auto flat_rotate = flatten_3D_matrix(rotate_m);
        const auto flat_shuffle = flatten_size_matrix(shuffle_v);

        if (!flat_shift.empty()) {
            cuda_assert(cudaMemcpyToSymbol(cec17cuda::c_shift, flat_shift.data(), sizeof(double) * flat_shift.size()));
        }
        if (!flat_rotate.empty()) {
            cuda_assert(cudaMalloc(&cuda_rotate[device_id], sizeof(double) * flat_rotate.size()));
            cuda_assert(cudaMemcpy(cuda_rotate[device_id], flat_rotate.data(), sizeof(double) * flat_rotate.size(),
                cudaMemcpyHostToDevice));
            cuda_assert(cudaMemcpyToSymbol(cec17cuda::c_rotate, &cuda_rotate[device_id], sizeof(cec17cuda::c_rotate)));
        }

        if (!flat_shuffle.empty()) {
            cuda_assert(cudaMalloc(&cuda_shuffle[device_id], sizeof(uint) * flat_shuffle.size()));
            cuda_assert(cudaMemcpy(cuda_shuffle[device_id], flat_shuffle.data(), sizeof(uint) * flat_shuffle.size(),
                cudaMemcpyHostToDevice));
            cuda_assert(
                cudaMemcpyToSymbol(cec17cuda::c_shuffle, &cuda_shuffle[device_id], sizeof(cec17cuda::c_shuffle)));
        }
    }

    void cec17::cuda_evaluate(const double *d_x, double *d_f, const size_t n, cudaStream_t stream) const {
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
        cec17cuda::evaluate<<<n,threads,0,stream>>>(d_x, d_f, fun, get_D());
    }
}
