/**
 * @file        algorithm.cpp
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

#include "algorithm.hpp"
#include <thread>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace ssce::core {
void algorithm::register_options(cxxopts::Options &options) {
    add_option(options, "nfesLmt", "Maximum number of function evaluations", nfes_lmt_,
               std::to_string(std::numeric_limits<size_t>::max()));
    add_option(options, "runtimeLmt", "Runtime limit", runtime_lmt,
               std::to_string(std::numeric_limits<unsigned int>::max()));
    add_option(options, "bkt", "Best known target fitness value", bkt_, "0");
    add_option(options, "algThreads", "Number of algorithm threads", num_threads, "1");
    add_option(options, "log", "Log level", log_level_, "0");
    add_option(options, "samplingNFEs", "NFEs values for sampling", sampling_nfes_, {});
}

bool algorithm::run(std::unique_ptr<problem> &run_prob) {
    std::condition_variable_any cv;
    std::mutex m;
    bool finished = false;
    stop = false;
    worker_exception_ = nullptr;
#ifdef USE_MPI
    // Nodes can finish the previous run at different times, for example because of a slow file
    // system. They must start together, before the timer and the runtime measurement, otherwise
    // the runtime limit of a node would include waiting for the others.
    if (is_mpi() && get_num_nodes() > 1 && MPI_Barrier(MPI_COMM_WORLD) != MPI_SUCCESS) {
        std::cerr << "> Error: MPI_Barrier(run start) failed" << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
        return false;
    }
#endif
    std::jthread timer([&]() {
        std::unique_lock lk(m);
        if (!cv.wait_for(lk, std::chrono::seconds(runtime_lmt), [&] { return finished; })) {
            stop = true;
        }
    });
    std::vector<std::thread> threads;
    try {
        this->prob = std::move(run_prob);
        init();
        if (num_threads == 0)
            throw std::runtime_error("Number of threads is 0!");
        std::vector<std::mt19937> rng(num_threads);

        // Proper seeding: seed rng[0] first, then use it to seed others.
        rng[0].seed(get_seed());
        for (size_t i = 1; i < num_threads; ++i) {
            rng[i].seed(rng[0]());
        }

        for (size_t t = 0; t < num_threads; t++) {
            threads.emplace_back(&algorithm::thread_main, this, std::ref(rng[t]), t);
        }

        for (auto &t : threads)
            t.join();

        if (worker_exception_)
            std::rethrow_exception(worker_exception_);
        {
            std::lock_guard lk(m);
            finished = true;
        }
        cv.notify_all();
        finalize();
        timer.join();
        return true;
    } catch (const std::exception &e) {
        stop = true;
        break_barrier();
        for (auto &t : threads)
            if (t.joinable())
                t.join();
        {
            std::lock_guard lk(m);
            finished = true;
        }
        cv.notify_all();
        timer.join();
        std::cerr << "> Error: " << e.what() << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
    } catch (...) {
        stop = true;
        break_barrier();
        for (auto &t : threads)
            if (t.joinable())
                t.join();
        {
            std::lock_guard lk(m);
            finished = true;
        }
        cv.notify_all();
        timer.join();
        std::cerr << "> Unknown exception" << std::endl;
        error_occurred.store(true, std::memory_order_relaxed);
    }
    return false;
}

void algorithm::init() {
    prob_name = prob->get_name();
    start_time = std::chrono::steady_clock::now();
#ifdef USE_MPI
    if (is_mpi())
        mpi_stop = false;
#endif
    prob->init();
    D = prob->get_D();
    // Checked after prob->init(), because some problems set the dimension there.
    if (D == 0)
        throw std::invalid_argument("Parameter D must be at least 1, got 0.");
    if (log_level_) {
        const std::string gz_filename = label_ + ".json.gz";
        gz_file = gzopen(gz_filename.c_str(), "wt");
        if (gz_file == nullptr)
            throw std::runtime_error("Cannot open log file: " + gz_filename);
        gzputs(gz_file, "[\n");
        const int rc = gzflush(gz_file, Z_SYNC_FLUSH);
        if (rc != Z_OK)
            throw std::runtime_error("Failed to flush gzipped output file: " + gz_filename);
    }
    sync_point = std::make_unique<core::barrier>();
    sync_point->reset(num_threads);
    target_reached = false;
    nfes = b_nfes = 0;
    runtime = b_runtime = 0;
    if (bkt_)
        set_bkt_fitness();
    first_log = true;
    next_iteration_stop_.store(false, std::memory_order_relaxed);
}

void algorithm::finalize() {
    runtime = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time).count();
    speed = static_cast<size_t>(static_cast<double>(nfes) / runtime);
    if (get_log_level() >= 1) {
        if (!sampling())
            write_log();
        const bool written = gzputs(gz_file, "\n]") > 0;
        // Buffered data are written when the file is closed, so errors can occur only here.
        if (gzclose(gz_file) != Z_OK || !written)
            throw std::runtime_error("Failed to write log file: " + label_ + ".json.gz");
    }
    if (prob != nullptr)
        prob->finalize();
}

void algorithm::best_solution(const size_t num_logs) {
    const auto end = std::chrono::steady_clock::now();
    runtime = std::chrono::duration<double>(end - start_time).count();
    b_runtime = runtime;
    b_nfes = nfes;
    speed = static_cast<size_t>(static_cast<double>(nfes) / runtime);
    if (log_level_ && num_logs > 0 && sampling_nfes_.empty()) {
        const std::string entry = get_json_log().dump();
        for (size_t i = 0; i < num_logs; i++) {
            if (!first_log)
                gzputs(gz_file, ",\n");
            gzputs(gz_file, entry.c_str());
            first_log = false;
        }
        const int rc = gzflush(gz_file, Z_SYNC_FLUSH);
        if (rc != Z_OK)
            throw std::runtime_error("Failed to flush gzipped output file");
    }
}

bool algorithm::next_iteration() {
    barrier();
    bool should_stop = stop.load();
#ifdef USE_MPI
    should_stop = should_stop || mpi_stop.load();
#endif
    if (should_stop)
        next_iteration_stop_.store(true, std::memory_order_relaxed);
    barrier();
    should_stop = next_iteration_stop_.load(std::memory_order_relaxed);
    if (!should_stop)
        return true;
    barrier();
    next_iteration_stop_.store(false, std::memory_order_relaxed);
    return false;
}

void algorithm::write_log() {
    const auto end = std::chrono::steady_clock::now();
    runtime = std::chrono::duration<double>(end - start_time).count();
    speed = static_cast<size_t>(static_cast<double>(nfes) / runtime);
    if (first_log) {
        gzputs(gz_file, get_json_log().dump().c_str());
        first_log = false;
    } else {
        gzputs(gz_file, ",\n");
        gzputs(gz_file, get_json_log().dump().c_str());
    }
    const int rc = gzflush(gz_file, Z_SYNC_FLUSH);
    if (rc != Z_OK)
        throw std::runtime_error("Failed to flush gzipped output file");
}

bool algorithm::is_sample_nfes() const {
    if (const auto it =
            std::ranges::find_if(sampling_nfes_, [&](const size_t x) { return x == nfes; });
        it != sampling_nfes_.end())
        return true;
    return false;
}

void algorithm::set_parameters() {
    add_result("D", D);
    add_result("algorithm", interface::name);
    add_result("problem", prob_name);
    add_result("seed", seed_);
    add_result("runtime", runtime);
    add_result("bruntime", b_runtime);
    add_result("nfes", nfes);
    add_result("bnfes", b_nfes);
    add_result("speed", speed);
    add_result("target", target_reached);

    add_log("runtime", runtime);
    add_log("bruntime", b_runtime);
    add_log("nfes", nfes);
    add_log("bnfes", b_nfes);
    add_log("speed", speed);
    add_log("target", target_reached);

    add_info("description", desc);
    add_info("type", type);
}

void algorithm::thread_main(std::mt19937 &rng, const size_t tid) {
    try {
        main(rng, tid);
    } catch (const barrier_exception &) {
    } catch (const std::exception &e) {
        signal_worker_failure(std::current_exception());
    } catch (...) {
        signal_worker_failure(std::current_exception());
    }
}

void algorithm::signal_worker_failure(const std::exception_ptr &e) {
    {
        std::lock_guard lock(worker_exception_mutex_);
        if (!worker_exception_)
            worker_exception_ = e;
    }
    stop = true;
    break_barrier();
}
} // namespace ssce::core