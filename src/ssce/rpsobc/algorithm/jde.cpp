/**
 * @file        jde.cpp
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

#include "jde.hpp"

namespace ssce::rpsobc::algorithm {
void jde::add_info() {
    interface::add_info(
        "Paper", std::string("J. Brest, S. Greiner, B. Bošković, M. Mernik and V. Žumer, ") +
                     "Self-Adapting Control Parameters in Differential Evolution: " +
                     "A Comparative Study on Numerical Benchmark Problems, " +
                     "in IEEE Transactions on Evolutionary Computation, " +
                     "vol. 10, no. 6, pp. 646-657, Dec. 2006, doi: 10.1109/TEVC.2006.872133.");
}

void jde::register_options(cxxopts::Options &options) {
    algorithm::register_options(options);
    add_option(options, "Np", "Population size", Np, "100");
    add_option(options, "strategy",
               std::string("Algorithm strategy ") + "(rand1, rand2,best1, best2, " +
                   "currentBest1, currentRand1)",
               strategy, {""});
}

void jde::init() {
    check_parameter(Np >= 1, "Np", "at least 1", static_cast<double>(Np));
    initialize();
    initialize_evaluator(Np);
    pop.init(Np, get_D(), get_chunk(), get_num_threads());
    trial.init(Np, get_D(), get_chunk(), get_num_threads());
    _pop.resize(Np, {0.5, 0.9});
    _trial.resize(Np, {0.5, 0.9});
    if (strategy.empty())
        strategy.emplace_back("rand1");
    size_t idx = 0;
#ifdef USE_MPI
    if (is_mpi())
        idx = get_node_rank() % strategy.size();
#endif
    // The strategies select different individuals, so the population must be large enough.
    size_t min_Np = 0;
    if (strategy[idx] == "rand1") {
        fun_strategy = &jde::rand1;
        min_Np = 4;
    } else if (strategy[idx] == "rand2") {
        fun_strategy = &jde::rand2;
        min_Np = 6;
    } else if (strategy[idx] == "best1") {
        fun_strategy = &jde::best1;
        min_Np = 3;
    } else if (strategy[idx] == "best2") {
        fun_strategy = &jde::best2;
        min_Np = 5;
    } else if (strategy[idx] == "currentBest1") {
        fun_strategy = &jde::currentBest1;
        min_Np = 3;
    } else if (strategy[idx] == "currentRand1") {
        fun_strategy = &jde::currentRand1;
        min_Np = 4;
    } else
        throw std::runtime_error("Unknown jDE strategy: " + strategy[idx]);
    if (Np < min_Np)
        throw std::runtime_error("Strategy " + strategy[idx] + " requires Np >= " +
                                 std::to_string(min_Np));
}

void jde::rand1(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2, i3;
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            do {
                i3 = disNp(rng);
            } while (i3 == i || i3 == i2 || i3 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            const double *__restrict p3 = pop.ind(i3);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = p1[j] + *F * (p2[j] - p3[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

void jde::rand2(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2, i3, i4, i5;
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            do {
                i3 = disNp(rng);
            } while (i3 == i || i3 == i2 || i3 == i1);
            do {
                i4 = disNp(rng);
            } while (i4 == i || i4 == i3 || i4 == i2 || i4 == i1);
            do {
                i5 = disNp(rng);
            } while (i5 == i || i5 == i4 || i5 == i3 || i5 == i2 || i5 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            const double *__restrict p3 = pop.ind(i3);
            const double *__restrict p4 = pop.ind(i4);
            const double *__restrict p5 = pop.ind(i5);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = p1[j] + *F * (p2[j] - p3[j]) + *F * (p4[j] - p5[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

void jde::best1(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2;
    const std::vector<double> best = get_best_solution();
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = best[j] + *F * (p1[j] - p2[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

void jde::best2(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2, i3, i4;
    const std::vector<double> best = get_best_solution();
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            do {
                i3 = disNp(rng);
            } while (i3 == i || i3 == i2 || i3 == i1);
            do {
                i4 = disNp(rng);
            } while (i4 == i || i4 == i3 || i4 == i2 || i4 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            const double *__restrict p3 = pop.ind(i3);
            const double *__restrict p4 = pop.ind(i4);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = best[j] + *F * (p1[j] - p2[j]) + *F * (p3[j] - p4[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

void jde::currentBest1(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2;
    const std::vector<double> best = get_best_solution();
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = p[j] + *F * (best[j] - p[j]) + *F * (p1[j] - p2[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

void jde::currentRand1(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disNp(0, Np - 1);
    const size_t D = get_D();
    std::uniform_int_distribution<size_t> disD(0, D - 1);
    size_t i1, i2, i3;
    for (const auto [start, end] : trial.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict F = &_trial[i].F;
            double *__restrict Cr = &_trial[i].Cr;
            if (dis01(rng) < 0.1)
                *F = 0.1 + dis01(rng) * 0.9;
            else
                *F = _pop[i].F;
            if (dis01(rng) < 0.1)
                *Cr = dis01(rng);
            else
                *Cr = _pop[i].Cr;

            do {
                i1 = disNp(rng);
            } while (i1 == i);
            do {
                i2 = disNp(rng);
            } while (i2 == i || i2 == i1);
            do {
                i3 = disNp(rng);
            } while (i3 == i || i3 == i2 || i3 == i1);
            const size_t jrand = disD(rng);
            double *__restrict t = trial.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(i1);
            const double *__restrict p2 = pop.ind(i2);
            const double *__restrict p3 = pop.ind(i3);
            for (size_t j = 0; j < D; j++) {
                if (dis01(rng) < *Cr || jrand == j) {
                    t[j] = p[j] + *F * (p1[j] - p[j]) + *F * (p2[j] - p3[j]);
                    if (t[j] < get_min(j))
                        t[j] = get_min(j);
                    else if (t[j] > get_max(j))
                        t[j] = get_max(j);
                } else
                    t[j] = p[j];
            }
        }
        async_eval(trial, start, end, tid);
    }
    sync_eval(trial, tid);
}

inline void jde::selection(const size_t tid) {
    for (const auto [start, end] : pop.get_chunks(tid))
        for (size_t i = start; i < end; i++) {
            if (trial.fit(i) <= pop.fit(i)) {
                pop.load(i, trial.ind(i), trial.fit(i));
                _pop[i] = _trial[i];
            }
        }
}

void jde::main(std::mt19937 &rng, const size_t tid) {
    first_pop(pop, rng, tid);
    while (next_iteration()) {
        (this->*fun_strategy)(rng, tid);
        selection(tid);
    }
}
} // namespace ssce::rpsobc::algorithm
