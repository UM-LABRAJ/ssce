/**
 * @file        lshade.cpp
 * @author      Original: Ryoji Tanabe; Modifications: Borko Bošković (borko.boskovic@um.si)
 *
 * @note        Based on code from "CEC 2014" by Ryoji Tanabe
 *              Original source: https://ryojitanabe.github.io/publication
 *              Ryoji Tanabe granted us permission to publish a modified version of the algorithm
 * under the GPL‑3.0 license.
 *
 * @copyright   Original (c) 2014 Ryoji Tanabe;
 *              Modifications (c) 2026 Borko Bošković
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

#include "lshade.hpp"

namespace ssce::rpsobc::algorithm {
void lshade::register_options(cxxopts::Options &options) {
    algorithm::register_options(options);
    add_option(options, "memSize", "Memory size for SF and CR", memory_size, "6");
    add_option(options, "arcRate", "Archive rate (controls archive size)", arc_rate, "2.6");
    add_option(options, "bestRate", "Rate of p-best individuals", best_rate, "0.11");
}

void lshade::parameters() {
    add_info(
        "Paper",
        std::string("R. Tanabe and A. S. Fukunaga, ") +
            "Improving the search performance of SHADE using linear population size reduction, " +
            "2014 IEEE Congress on Evolutionary Computation (CEC)," +
            "Beijing, China, 2014, pp. 1658-1665, doi: 10.1109/CEC.2014.6900380.");
}

void lshade::init() {
    check_parameter(memory_size >= 1, "memSize", "at least 1", static_cast<double>(memory_size));
    check_parameter(arc_rate >= 0, "arcRate", "at least 0", arc_rate);
    check_parameter(best_rate > 0 && best_rate <= 1, "bestRate", "in (0, 1]", best_rate);

    initialize(); // Some problems set the dimension here, so max_Np must be computed afterwards.
    max_Np = static_cast<int64_t>(get_D()) * 18;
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
    memory_sf.resize(memory_size, 0.5);
    memory_cr.reserve(memory_size);
    memory_cr.clear();
    memory_cr.resize(memory_size, 0.5);
    sorted_idx.reserve(max_Np);
    sorted_idx.resize(max_Np);
    success_sf.reserve(max_Np);
    success_sf.clear();
    success_cr.reserve(max_Np);
    success_cr.clear();
    dif_fitness.reserve(max_Np);
    dif_fitness.clear();
    arc_ind_count = 0;
    memory_pos = 0;
}

void lshade::sort() {
    iota(sorted_idx.begin(), sorted_idx.end(), 0);
    std::ranges::sort(sorted_idx,
                      [this](const size_t a, const size_t b) { return pop.fit(a) < pop.fit(b); });
}

void lshade::current_to_pbest_archive(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    std::uniform_int_distribution<size_t> disD(0, get_D() - 1);
    size_t p_num = static_cast<size_t>(round(static_cast<double>(pop.size()) * best_rate)), r1, r2;
    std::uniform_int_distribution<size_t> disNp(0, pop.size() - 1);
    std::uniform_int_distribution<size_t> disNpArc(0, pop.size() + arc_ind_count - 1);
    if (p_num <= 1)
        p_num = 2;

    for (const auto [start, end] : children.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            const size_t random_selected_period = rng() % memory_size;
            const double mu_sf = memory_sf[random_selected_period];
            if (const double mu_cr = memory_cr[random_selected_period]; mu_cr == -1) {
                pop_cr[i] = 0;
            } else {
                std::normal_distribution<> gauss(mu_cr, 0.1);
                pop_cr[i] = gauss(rng);
                if (pop_cr[i] > 1)
                    pop_cr[i] = 1;
                else if (pop_cr[i] < 0)
                    pop_cr[i] = 0;
            }
            do {
                std::cauchy_distribution<> cauchy(mu_sf, 0.1);
                pop_sf[i] = cauchy(rng);
            } while (pop_sf[i] <= 0);
            if (pop_sf[i] > 1)
                pop_sf[i] = 1;

            const size_t p_best = sorted_idx[rng() % p_num];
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
                        t[j] = p[j] + pop_sf[i] * (pb[j] - p[j]) + pop_sf[i] * (p1[j] - arc[j]);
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
                        t[j] = p[j] + pop_sf[i] * (pb[j] - p[j]) + pop_sf[i] * (p1[j] - p2[j]);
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

void lshade::selection(std::mt19937 &rng) {
    for (size_t i = 0; i < pop.size(); i++) {
        if (children.fit(i) == pop.fit(i)) {
            pop.load(i, children.ind(i), children.fit(i));
        } else if (children.fit(i) < pop.fit(i)) {
            dif_fitness.push_back(fabs(pop.fit(i) - children.fit(i)));
            success_sf.push_back(pop_sf[i]);
            success_cr.push_back(pop_cr[i]);
            // archive the replaced parent before it is overwritten by the child
            if (archive.size() > 1) {
                if (arc_ind_count < archive.size()) {
                    std::copy_n(pop.ind(i), get_D(), archive[arc_ind_count].begin());
                    arc_ind_count++;
                } else {
                    std::copy_n(pop.ind(i), get_D(), archive[rng() % archive.size()].begin());
                }
            }
            pop.load(i, children.ind(i), children.fit(i));
        }
    }
}

void lshade::update_memory() {
    if (!success_sf.empty()) {
        double temp_sum_sf = 0, temp_sum_cr = 0, sum = 0;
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
        memory_pos++;
        if (memory_pos >= memory_size)
            memory_pos = 0;
        success_sf.clear();
        success_cr.clear();
        dif_fitness.clear();
    }
}

void lshade::reduce_population() {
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
        pop.erase_worst(reduction);
        children.resize(pop.size(), get_D());
        sorted_idx.resize(pop.size());
        archive.resize(static_cast<size_t>(static_cast<double>(pop.size()) * arc_rate));
        if (arc_ind_count > archive.size())
            arc_ind_count = archive.size();
    }
}

void lshade::main(std::mt19937 &rng, const size_t tid) {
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
