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
#include "evaluator/cpu.hpp"
#include "evaluator/cuda.hpp"
#include "problem.hpp"

#include <sstream>
#include <stdexcept>

namespace ssce::core::rpsobc {
void algorithm::parameters() {
    add_result("bfitness", bfitness);
    add_result("tfitness", tfitness);
    if (get_log_level() >= 2)
        add_result("bsolution", best_sol);

    add_log("bfitness", bfitness);
    add_log("tfitness", tfitness);
    if (get_log_level() >= 3)
        add_log("bsolution", best_sol);
}

void algorithm::set_bkt_fitness() {
    const auto *p = dynamic_cast<problem *>(get_problem());
    if (!p)
        throw std::runtime_error("Problem pointer is not rpsobc::problem");
    tfitness = p->get_bkt_fitness();
};

void algorithm::register_options(cxxopts::Options &options) {
    core::algorithm::register_options(options);
    add_option(options, "tfitness", "Target fitness value", tfitness,
               std::to_string(std::numeric_limits<double>::lowest()));
    add_option(options, "init", "Initial solution", init_sol, {});
    add_option(options, "samplingFit", "Fitness values for sampling", sampling_fit_, {});
#ifdef USE_MPI
    add_option(options, "mpiSync", "MPI synchronization period.", mpi_sync, "0.5");
#endif
}

void algorithm::check_parameter(const bool valid, const std::string &name,
                                const std::string &range, const double value) {
    if (valid)
        return;
    std::ostringstream msg;
    msg << "Parameter " << name << " must be " << range << ", got " << value << ".";
    throw std::invalid_argument(msg.str());
}

void algorithm::initialize() {
    if (!sampling_fit_.empty() && core::algorithm::sampling())
        throw std::invalid_argument("Options samplingFit and samplingNFEs cannot be combined");
    for (size_t i = 1; i < sampling_fit_.size(); i++)
        if (!(sampling_fit_[i] < sampling_fit_[i - 1]))
            throw std::invalid_argument("Values of samplingFit must be in decreasing order");
    core::algorithm::init();
    auto *problem_ptr = dynamic_cast<problem *>(get_problem());
    if (!problem_ptr)
        throw std::runtime_error("Problem pointer is not of expected type rpsobc::problem");
    if (is_bkt())
        tfitness = problem_ptr->get_bkt_fitness();
    tfitness += problem_ptr->get_epsilon();
    min = problem_ptr->get_min();
    max = problem_ptr->get_max();
    check_init_solution();
    bfitness = std::numeric_limits<double>::max();
    best_sol.resize(get_D());
    sample_idx = 0;
#ifdef USE_MPI
    if (is_mpi() && get_num_nodes() > 1)
        mpi_.reset(mpi_sync, get_D(), get_num_nodes(), get_node_rank());
#endif
}

void algorithm::check_init_solution() const {
    if (init_sol.empty())
        return;
    std::ostringstream msg;
    msg.precision(std::numeric_limits<double>::digits10);
    if (init_sol.size() != get_D()) {
        msg << "Initial solution has " << init_sol.size() << " values, but the problem dimension is "
            << get_D() << ".";
        throw std::invalid_argument(msg.str());
    }
    for (size_t j = 0; j < init_sol.size(); j++) {
        if (init_sol[j] < min[j] || init_sol[j] > max[j]) {
            msg << "Value " << j + 1 << " of the initial solution must be in the range [" << min[j]
                << ", " << max[j] << "], got " << init_sol[j] << ".";
            throw std::invalid_argument(msg.str());
        }
    }
}

void algorithm::initialize_evaluator(const size_t max_Np) {
    auto *problem_ptr = dynamic_cast<problem *>(get_problem());
    if (!problem_ptr)
        throw std::runtime_error("Problem pointer is not of expected type rpsobc::problem");
    const std::string eval = problem_ptr->get_evaluator();
    if (eval == "cpu")
        evaluator = std::make_unique<evaluator::cpu>(*problem_ptr, get_num_threads(), max_Np);
#ifdef SSCE_CUDA_VERSION
    if (eval == "cuda")
        evaluator = std::make_unique<evaluator::cuda>(*problem_ptr, get_num_threads(), max_Np,
                                                      problem_ptr->get_gpus());
#endif
    if (!evaluator)
        throw std::runtime_error("Unknown evaluator type: " + eval);
    set_num_threads(evaluator->get_num_threads());
}

void algorithm::finalize() {
    // Record the statistics first, so they do not include waiting for other nodes.
    core::algorithm::finalize();
#ifdef USE_MPI
    if (is_mpi() && get_num_nodes() > 1) {
        if (!is_mpi_stop())
            mpi_.wait_for_all(bfitness, best_sol, get_target_reached() && !sampling_pending());
        mpi_.finalize();
    }
#endif
}

void algorithm::best_solution(const population &pop, const size_t idx) {
    bfitness = pop.fit(idx);
    if (bfitness <= tfitness)
        set_target_reached(true);
    std::copy_n(pop.ind(idx), get_D(), best_sol.data());
    size_t num_logs = 1;
    if (!sampling_fit_.empty()) {
        // One improvement can reach several thresholds; each of them gets its own log entry.
        num_logs = 0;
        while (sample_idx < sampling_fit_.size() && bfitness < sampling_fit_[sample_idx]) {
            sample_idx++;
            num_logs++;
        }
    }
    if (get_target_reached() && !sampling_pending())
        set_stop(true);
    core::algorithm::best_solution(num_logs);
}

void algorithm::first_pop(population &pop, std::mt19937 &rng, const size_t tid) {
    const auto &chunks = pop.get_chunks(tid);
    if (!init_sol.empty()) {
        for (const auto [start, end] : chunks) {
            for (size_t i = start; i < end; i++) {
                if (i == 0) {
                    pop.load(0, init_sol, std::numeric_limits<double>::max());
                    continue;
                }
                double *__restrict__ ind = pop.ind(i);
                for (size_t j = 0; j < get_D(); j++) {
                    const double mean = init_sol[j];
                    const double std = (max[j] - min[j]) * 0.05;
                    std::normal_distribution<> dist(mean, std);
                    ind[j] = dist(rng);
                    if (ind[j] < min[j])
                        ind[j] = min[j];
                    else if (ind[j] > max[j])
                        ind[j] = max[j];
                }
            }
            evaluator->async_evaluate(pop, start, end, tid);
        }
    } else {
        for (const auto [start, end] : chunks) {
            for (size_t i = start; i < end; i++) {
                double *__restrict__ ind = pop.ind(i);
                for (size_t j = 0; j < get_D(); j++) {
                    std::uniform_real_distribution dist(min[j], max[j]);
                    ind[j] = dist(rng);
                }
            }
            evaluator->async_evaluate(pop, start, end, tid);
        }
    }
    sync_eval(pop, tid);
}

void algorithm::sync_eval(population &pop, const size_t tid) {
    evaluator->wait_for_evaluation(tid);
    barrier();
    const bool sample = sampling();
    if (tid == 0) {
        for (size_t i = 0; i < pop.size(); i++) {
            inc_nfes();
            if (pop.fit(i) < bfitness)
                best_solution(pop, i);
            if (sample && is_sample_nfes())
                write_log();
            // Solutions beyond the limit are already evaluated, but must not be counted or used.
            if (get_nfes() >= get_nfes_lmt())
                break;
        }
#ifdef USE_MPI
        if (is_mpi() && get_num_nodes() > 1)
            mpi_tick(pop);
#endif
    }
    barrier();
}

#ifdef USE_MPI
void algorithm::mpi_tick(population &pop) {
    mpi_.tick(
        bfitness, best_sol, get_target_reached() && !sampling_pending(), should_stop(),
        [this, &pop](const std::vector<double> &sol, const double fitness) {
            if (fitness < bfitness) {
                best_solution(pop, pop.replace_most_similar(sol, fitness));
                std::cout << "[MPI rank " << get_node_rank() << "] received fitness=" << fitness
                          << " t=" << MPI_Wtime() << "\n"
                          << std::flush;
            }
        },
        [this](const bool stop) { set_mpi_stop(stop); });
}
#endif
} // namespace ssce::core::rpsobc
