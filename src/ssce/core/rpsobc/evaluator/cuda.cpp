/**
 * @file        cuda.cpp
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

#ifdef SSCE_CUDA_VERSION

#include "cuda.hpp"
#include "ssce/core/rpsobc/problem.hpp"
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace ssce::core::rpsobc::evaluator {

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        const cudaError_t _e = (call);                                                             \
        if (_e != cudaSuccess)                                                                     \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e) +        \
                                     " (" __FILE__ ":" + std::to_string(__LINE__) + ")");          \
    } while (0)

cuda::cuda(problem &prob, const size_t num_threads, const size_t MAX_Np,
           const std::vector<size_t> &devices)
    : evaluator(prob, "cuda", num_threads, MAX_Np), devices_(devices), mode_(prob.get_gpu_mode()) {
    configure();
    slots_.resize(num_threads_);
    current_slot.resize(num_threads_, 0);
}

void cuda::configure() {
    const size_t num_devices = count_devices();
    if (num_devices == 0)
        throw std::runtime_error("No CUDA devices available");
    if (devices_.empty()) {
        devices_.resize(num_devices);
        std::iota(devices_.begin(), devices_.end(), 0);
    }
    for (const size_t d : devices_) {
        if (d >= num_devices)
            throw std::runtime_error("Invalid CUDA device ID: " + std::to_string(d));
        prob_.cuda_init(d);
    }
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

cuda::~cuda() { free_slots(); }

void cuda::select_device(const size_t tid) const {
    CUDA_CHECK(cudaSetDevice(static_cast<int>(devices_[tid % devices_.size()])));
}

void cuda::add_slot(const size_t tid, const size_t ck) {
    Slot s;
    s.ck = ck;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&s.d_in), chunk_ * D_ * sizeof(double)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&s.d_out), chunk_ * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&s.h_in), chunk_ * D_ * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&s.h_out), chunk_ * sizeof(double)));
    CUDA_CHECK(cudaStreamCreate(&s.stream));
    CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    if (slots_.size() <= tid)
        throw std::runtime_error("No slots available for thread " + std::to_string(tid));
    slots_[tid].push_back(std::move(s));
}

void cuda::free_slot(Slot &s) noexcept {
    if (s.graph != nullptr) {
        if (s.graph->exec) {
            cudaGraphExecDestroy(s.graph->exec);
            s.graph->exec = nullptr;
        }
        if (s.graph->graph) {
            cudaGraphDestroy(s.graph->graph);
            s.graph->graph = nullptr;
        }
        s.graph = nullptr;
    }
    if (s.done) {
        cudaEventDestroy(s.done);
        s.done = nullptr;
    }
    if (s.stream) {
        cudaStreamDestroy(s.stream);
        s.stream = nullptr;
    }
    if (s.h_in) {
        cudaFreeHost(s.h_in);
        s.h_in = nullptr;
    }
    if (s.h_out) {
        cudaFreeHost(s.h_out);
        s.h_out = nullptr;
    }
    if (s.d_in) {
        cudaFree(s.d_in);
        s.d_in = nullptr;
    }
    if (s.d_out) {
        cudaFree(s.d_out);
        s.d_out = nullptr;
    }
    s.ck = 0;
    s.fit_dst = nullptr;
}

void cuda::free_slots() noexcept {
    for (size_t tid = 0; tid < slots_.size(); tid++) {
        // An exception thrown from the destructor would terminate the program, so select_device()
        // must not be used here.
        cudaSetDevice(static_cast<int>(devices_[tid % devices_.size()]));
        for (auto &s : slots_[tid]) {
            if (s.stream)
                cudaStreamSynchronize(s.stream);
            free_slot(s);
        }
    }
    slots_.clear();
}

void cuda::async_evaluate(population &pop, const size_t from, const size_t to, const size_t tid) {
    const size_t ck = to - from;
    if (ck == 0)
        return;
    if (slots_.size() <= tid)
        throw std::runtime_error("No CUDA slots available for thread " + std::to_string(tid));
    if (ck > chunk_)
        throw std::runtime_error("CUDA chunk size exceeds fixed slot capacity");

    if (current_slot[tid] >= slots_[tid].size()) {
        if (slots_[tid].empty())
            select_device(tid);
        add_slot(tid, ck);
    }

    Slot &slot = slots_[tid][current_slot[tid]];
    auto &[n, h_in, h_out, fit_dst, d_in, d_out, stream, done, graph] = slot;
    fit_dst = pop.fit() + from;
    const double *src = pop.ind(from);
    if (graph != nullptr && n != ck) {
        cudaGraphExecDestroy(graph->exec);
        cudaGraphDestroy(graph->graph);
        graph = nullptr;
        n = ck;
    }
    std::memcpy(h_in, src, n * D_ * sizeof(double));

    if (graph == nullptr) {
        graph = std::make_unique<GraphExec>();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CUDA_CHECK(
            cudaMemcpyAsync(d_in, h_in, n * D_ * sizeof(double), cudaMemcpyHostToDevice, stream));
        prob_.cuda_evaluate(d_in, d_out, n, stream);
        // Kernel launches do not return errors, e.g., when a kernel needs too much shared memory.
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(
            cudaMemcpyAsync(h_out, d_out, n * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph->graph));
        CUDA_CHECK(cudaGraphInstantiate(&graph->exec, graph->graph, nullptr, nullptr, 0));
    }

    CUDA_CHECK(cudaGraphLaunch(graph->exec, stream));
    CUDA_CHECK(cudaEventRecord(done, stream));
    current_slot[tid]++;
}

void cuda::wait_for_evaluation(const size_t tid) {
    if (slots_.size() <= tid)
        throw std::runtime_error("No CUDA slots available for thread " + std::to_string(tid));
    for (size_t i = 0; i < current_slot[tid]; ++i) {
        Slot &s = slots_[tid][i];
        CUDA_CHECK(cudaEventSynchronize(s.done));
        std::memcpy(s.fit_dst, s.h_out, s.ck * sizeof(double));
        s.fit_dst = nullptr;
    }
    current_slot[tid] = 0;
}

size_t cuda::count_devices() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess)
        return 0;
    return static_cast<size_t>(count);
}
} // namespace ssce::core::rpsobc::evaluator

#endif // SSCE_CUDA_VERSION
