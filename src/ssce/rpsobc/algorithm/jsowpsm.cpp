/**
 * @file        jsowpsm.cpp
 * @author      Original: Ryoji Tanabe; Modifications: Jan Popič (jan.popic1@um.si),
 * Borko Bošković (borko.boskovic@um.si) and Janez Brest (janez.brest@um.si)
 * @date        Original: 2014; Modifications: 2026
 *
 * @note        Based on code from "CEC 2014" by Ryoji Tanabe
 *              Original source: https://ryojitanabe.github.io/publication
 *              Ryoji Tanabe granted us permission to publish a modified version of the algorithm
 * under the GPL‑3.0 license.
 *
 * @copyright   Original (c) 2014 Ryoji Tanabe;
 *              Modifications (c) 2026 Jan Popič
 *
 * This file is part of Scalable Stochastic Computing Environment.
 *
 * Scalable Stochastic Computing Environment is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 3
 * as published by the Free Software Foundation.
 *
 * Scalable Stochastic Computing Environment is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 * See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "jsowpsm.hpp"

namespace ssce::rpsobc::algorithm {
void jsowpsm::register_options(cxxopts::Options &options) {
    algorithm::register_options(options);
    add_option(options, "memSize", "Memory size for SF and CR", memory_size, "5");         // jSO
    add_option(options, "arcRate", "Archive rate (controls archive size)", arc_rate, "1"); // jSO
    add_option(options, "bestRate", "Rate of p-best individuals", g_best_rate, "0.25");    // jSO
    add_option(options, "radius", "Radius for closeness (sqrt(DIM)/RADIUS).", RADIUS,
               "100"); // jSOwPSM
    add_option(options, "clustStop", "Cutoff for clustering at clustStop*maxNFES.", PSM_CUTOFF,
               "1.0"); // jSOwPSM
    add_option(options, "pPercent", "Percent of p_num to get used (p_num = pPercent * p_num).",
               P_PERCENT,
               "0.8"); // jSOwPSM
}

void jsowpsm::parameters() {
    add_info("Paper",
             std::string("J. Popič, B. Bošković, J. Brest, ") +
                 "Improving mutation strategies in differential evolution with a new pbest "
                 "selection mechanism, " +
                 "Applied Soft Computing, 2025, (vol 185), doi: 10.1016/j.asoc.2025.113978.");
}

void jsowpsm::init() {
    // The last memory entry is fixed to 0.9, so adaptation needs at least one more.
    check_parameter(memory_size >= 2, "memSize", "at least 2", static_cast<double>(memory_size));
    check_parameter(arc_rate >= 0, "arcRate", "at least 0", arc_rate);
    check_parameter(g_best_rate > 0 && g_best_rate <= 1, "bestRate", "in (0, 1]", g_best_rate);
    check_parameter(RADIUS > 0, "radius", "greater than 0", RADIUS);
    check_parameter(PSM_CUTOFF >= 0 && PSM_CUTOFF <= 1, "clustStop", "in [0, 1]", PSM_CUTOFF);
    check_parameter(P_PERCENT > 0 && P_PERCENT <= 1, "pPercent", "in (0, 1]", P_PERCENT);

    initialize(); // Some problems set the dimension here, so max_Np must be computed afterwards.
    const size_t D = get_D();
    max_Np = static_cast<int64_t>(std::round(std::sqrt(D) * std::log(D) * 25.0)); // jSO
    max_Np = std::max<int64_t>(max_Np, 4); // The formula gives 0 for D = 1.
    initialize_evaluator(max_Np);
    pop.init(max_Np, get_D(), get_chunk(), get_num_threads());
    children.init(max_Np, get_D(), get_chunk(), get_num_threads());
    archive.reserve(static_cast<size_t>(std::round(static_cast<double>(max_Np) * arc_rate)));
    archive.resize(static_cast<size_t>(std::round(static_cast<double>(max_Np) * arc_rate)),
                   std::vector<double>(get_D()));
    pop_sf.reserve(max_Np);
    pop_sf.resize(max_Np);
    pop_cr.reserve(max_Np);
    pop_cr.resize(max_Np);
    memory_sf.reserve(memory_size);
    memory_sf.clear();
    memory_sf.resize(memory_size, 0.3); // jSO
    memory_cr.reserve(memory_size);
    memory_cr.clear();
    memory_cr.resize(memory_size, 0.8); // jSO
    sorted_idx.reserve(max_Np);
    sorted_idx.resize(max_Np);
    success_sf.reserve(pop.size());
    success_cr.reserve(pop.size());
    dif_fitness.reserve(pop.size());
    success_sf.reserve(max_Np);
    success_sf.clear();
    success_cr.reserve(max_Np);
    success_cr.clear();
    dif_fitness.reserve(max_Np);
    dif_fitness.clear();
    arc_ind_count = 0;
    memory_pos = 0;
    best_rate = g_best_rate; // jSO
}

void jsowpsm::sort() {
    iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::ranges::sort(sorted_idx,
                      [this](const size_t a, const size_t b) { return pop.fit(a) < pop.fit(b); });
}

double jsowpsm::euclidian_distance(const double *a, const double *b) {
    // TODO: Smart/er implementation of distance calculation. Consider adding it to base algorithm
    // class?
    double res = 0;
    const size_t ind_size = get_D();
    for (size_t i = 0; i < ind_size; i++)
        res += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(res);
}

void jsowpsm::current_to_pbest_archive(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disD(0, get_D() - 1);
    size_t r1, r2;

    size_t p_best, p_num;
    p_num = static_cast<size_t>(round(static_cast<double>(pop.size()) * best_rate));
    p_num = round(p_num * P_PERCENT); // jSOwPSM - reducing the base p_num by P_PERCENT

    double mu_sf, mu_cr;
    std::uniform_int_distribution<size_t> disNp(0, pop.size() - 1);
    std::uniform_int_distribution<size_t> disNpArc(0, pop.size() + arc_ind_count - 1);
    if (p_num <= 1)
        p_num = 2;

    for (const auto [start, end] : children.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            if (const size_t random_selected_period = rng() % memory_size;
                random_selected_period == memory_size - 1) {
                // jSO
                mu_sf = mu_cr = 0.9;
            } else {
                mu_sf = memory_sf[random_selected_period];
                mu_cr = memory_cr[random_selected_period];
            }
            if (mu_cr < 0) {
                pop_cr[i] = 0;
            } // jSO
            else {
                std::normal_distribution<double> gauss(mu_cr, 0.1);
                pop_cr[i] = gauss(rng);
                if (pop_cr[i] > 1)
                    pop_cr[i] = 1;
                else if (pop_cr[i] < 0)
                    pop_cr[i] = 0;
            }

            const double rtm = get_runtime(); // jSO
            if ((static_cast<double>(get_nfes()) < 0.25 * static_cast<double>(get_nfes_lmt()) &&
                 rtm < 0.25 * get_runtime_lmt()) &&
                pop_cr[i] < 0.7)
                pop_cr[i] = 0.7;
            if ((static_cast<double>(get_nfes()) < 0.5 * static_cast<double>(get_nfes_lmt()) &&
                 rtm < 0.5 * get_runtime_lmt()) &&
                pop_cr[i] < 0.6)
                pop_cr[i] = 0.6;

            do {
                std::cauchy_distribution<double> cauchy(mu_sf, 0.1);
                pop_sf[i] = cauchy(rng);
            } while (pop_sf[i] <= 0);

            if (pop_sf[i] > 1)
                pop_sf[i] = 1;

            if ((static_cast<double>(get_nfes()) < 0.6 * static_cast<double>(get_nfes_lmt()) &&
                 rtm < 0.6 * get_runtime_lmt()) &&
                pop_sf[i] > 0.7)
                pop_sf[i] = 0.7; // jSO

            // BEGIN - jSOwPSM
            const double radius = sqrt(get_D()) / RADIUS;
            do {
                size_t index = rng() % p_num;
                p_best = sorted_idx[index];
                if (index == 0)
                    break;

                if (get_nfes() < (get_nfes_lmt() * PSM_CUTOFF)) {
                    for (size_t ind = index; ind < std::min(pop.size(), 2 * p_num); ind++) {
                        bool tooClose = false;
                        for (size_t j = 0; j < ind; j++) {
                            if (euclidian_distance(pop.ind(sorted_idx[j]),
                                                   pop.ind(sorted_idx[ind])) < radius) {
                                tooClose = true;
                                break;
                            }
                        }
                        if (tooClose)
                            continue;
                        index = ind;
                        break;
                    }
                }
                p_best = sorted_idx[index];
            } while ((static_cast<double>(get_nfes()) < 0.0 * static_cast<double>(get_nfes_lmt()) &&
                      rtm < 0.0 * get_runtime_lmt()) &&
                     p_best == i); // TODO: set limits to 0.5 like in base jSO?
            // END - jSOwPSM

            double jF = pop_sf[i]; // jSO
            if (static_cast<double>(get_nfes()) < 0.2 * static_cast<double>(get_nfes_lmt()) &&
                rtm < 0.2 * get_runtime_lmt())
                jF = jF * 0.7;
            else if (static_cast<double>(get_nfes()) < 0.4 * static_cast<double>(get_nfes_lmt()) &&
                     rtm < 0.4 * get_runtime_lmt())
                jF = jF * 0.8;
            else
                jF = jF * 1.2;

            do {
                r1 = disNp(rng);
            } while (r1 == i);
            do {
                r2 = disNpArc(rng);
            } while ((r2 == i) || (r2 == r1));
            const size_t j_rand = disD(rng);

            double *__restrict t = children.ind(i);
            const double *__restrict p = pop.ind(i);
            const double *__restrict p1 = pop.ind(r1);
            const double *__restrict pb = pop.ind(p_best);
            if (r2 >= pop.size()) {
                r2 -= pop.size();
                const double *__restrict arc = archive[r2].data();
                for (size_t j = 0; j < get_D(); j++) {
                    if ((dis01(rng) < pop_cr[i]) || (j == j_rand)) {
                        t[j] = p[j] + jF * (pb[j] - p[j]) + pop_sf[i] * (p1[j] - arc[j]); // jSO
                        if (t[j] < get_min(j))
                            t[j] = (get_min(j) + p[j]) / 2;
                        else if (t[j] > get_max(j))
                            t[j] = (get_max(j) + p[j]) / 2;
                    } else {
                        t[j] = p[j];
                    }
                }
            } else {
                const double *__restrict p2 = pop.ind(r2);
                for (size_t j = 0; j < get_D(); j++) {
                    if ((dis01(rng) < pop_cr[i]) || (j == j_rand)) {
                        t[j] = p[j] + jF * (pb[j] - p[j]) + pop_sf[i] * (p1[j] - p2[j]); // jSO
                        if (t[j] < get_min(j))
                            t[j] = (get_min(j) + p[j]) / 2;
                        else if (t[j] > get_max(j))
                            t[j] = (get_max(j) + p[j]) / 2;
                    } else {
                        t[j] = p[j];
                    }
                }
            }
        }
        async_eval(children, start, end, tid);
    }
    sync_eval(children, tid);
}

void jsowpsm::selection(std::mt19937 &rng) {
    for (size_t i = 0; i < pop.size(); i++) {
        if (children.fit(i) == pop.fit(i)) {
            pop.load(i, children.ind(i), children.fit(i));
        } else if (children.fit(i) < pop.fit(i)) {
            dif_fitness.push_back(fabs(pop.fit(i) - children.fit(i)));
            success_sf.push_back(pop_sf[i]);
            success_cr.push_back(pop_cr[i]);
            if (archive.size() > 1) {
                if (arc_ind_count < archive.size()) {
                    std::copy_n(pop.ind(i), get_D(), archive[arc_ind_count].begin());
                    arc_ind_count++;
                } else {
                    std::copy_n(pop.ind(i), get_D(), archive[rng() % archive.size()].begin());
                }
            }
            pop.load(i, children.ind(i), children.fit(i)); // jSO
        }
    }
}

void jsowpsm::update_memory() {
    if (!success_sf.empty()) {
        double temp_sum_sf = 0, temp_sum_cr = 0, sum = 0;
        const double old_sf = memory_sf[memory_pos];
        const double old_cr = memory_cr[memory_pos]; // jSO
        for (size_t i = 0; i < success_sf.size(); i++)
            sum += dif_fitness[i];
        // Improvements can underflow to 0; weights would be 0/0 = NaN, so skip the update.
        if (sum <= 0) {
            success_sf.clear();
            success_cr.clear();
            dif_fitness.clear();
            return;
        }
        memory_sf[memory_pos] = memory_cr[memory_pos] = 0;
        for (size_t i = 0; i < success_sf.size(); i++) {
            const double weight = dif_fitness[i] / sum;
            memory_sf[memory_pos] += weight * success_sf[i] * success_sf[i];
            temp_sum_sf += weight * success_sf[i];
            memory_cr[memory_pos] += weight * success_cr[i] * success_cr[i];
            temp_sum_cr += weight * success_cr[i];
        }
        memory_sf[memory_pos] /= temp_sum_sf;
        if (temp_sum_cr == 0 || memory_cr[memory_pos] == -1)
            memory_cr[memory_pos] = -1;
        else
            memory_cr[memory_pos] /= temp_sum_cr;

        memory_sf[memory_pos] = (memory_sf[memory_pos] + old_sf) / 2.0; // jSO
        memory_cr[memory_pos] = (memory_cr[memory_pos] + old_cr) / 2.0; // jSO

        memory_pos++;
        if (memory_pos >= memory_size)
            memory_pos = 0;
        success_sf.clear();
        success_cr.clear();
        dif_fitness.clear();
    }
}

void jsowpsm::reduce_population() {
    constexpr int64_t min_Np = 4;
    // Limits can be exceeded, so the consumed share is bounded by 1.
    const double progress = std::min(
        1.0, std::max(static_cast<double>(get_nfes()) / static_cast<double>(get_nfes_lmt()),
                      get_runtime() / static_cast<double>(get_runtime_lmt())));
    const auto plan_pop_size = static_cast<size_t>(
        std::round(static_cast<double>(max_Np) + static_cast<double>(min_Np - max_Np) * progress));
    if (pop.size() > plan_pop_size) {
        size_t reduction = pop.size() - plan_pop_size;
        if (pop.size() - reduction < min_Np)
            reduction = pop.size() - min_Np;
        // pop.erase_worst_keep_order(reduction);
        pop.erase_worst(reduction);
        children.resize(pop.size(), get_D());
        sorted_idx.resize(pop.size());
        archive.resize(static_cast<size_t>(static_cast<double>(pop.size()) * arc_rate));
        best_rate = g_best_rate * (1.0 - 0.5 * progress); // jSO
        if (arc_ind_count > archive.size())
            arc_ind_count = archive.size();
    }
}

void jsowpsm::main(std::mt19937 &rng, const size_t tid) {
    first_pop(pop, rng, tid);
    if (tid == 0)
        sort();
    while (next_iteration()) {
        current_to_pbest_archive(rng, tid);
        if (tid == 0) {
            selection(rng);
            update_memory();
            reduce_population();
            sort();
        }
    }
}
} // namespace ssce::rpsobc::algorithm
