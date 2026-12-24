/**
 * @file        pso.cpp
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

#include "pso.hpp"

namespace ssce::rpsobc::algorithm {
void pso::register_options(cxxopts::Options &options) {
    algorithm::register_options(options);
    add_option(options, "Np", "Swarm size", Np, "50");
    add_option(options, "w", "Inertia weight", w, "0.729");
    add_option(options, "c1", "Cognitive learning factor", c1, "1.49445");
    add_option(options, "c2", "Social learning factor", c2, "1.49445");
}

void pso::parameters() {
    add_info("Paper1",
             std::string("J. Kennedy and R. Eberhart, Particle swarm optimization, ") +
                 "Proceedings of ICNN'95 - International Conference on Neural Networks, " +
                 "Perth, WA, Australia, 1995, pp. 1942-1948 vol.4, doi: 10.1109/ICNN.1995.488968.");
    add_info("Paper2",
             std::string("Wang, D., Tan, D. & Liu, L. Particle swarm optimization algorithm: ") +
                 "an overview. Soft Comput 22, 387–408 (2018). doi: 10.1007/s00500-016-2474-6");
}

void pso::init() {
    check_parameter(Np >= 1, "Np", "at least 1", static_cast<double>(Np));
    check_parameter(c1 >= 0, "c1", "at least 0", c1);
    check_parameter(c2 >= 0, "c2", "at least 0", c2);
    initialize();
    initialize_evaluator(Np);
    pop.init(Np, get_D(), get_chunk(), get_num_threads());
    best_particle.init(Np, get_D(), get_chunk(), get_num_threads());
    velocity = std::vector(Np, std::vector<double>(get_D()));
    std::mt19937_64 rand(get_seed());
    std::uniform_real_distribution<> dis01(0, 1);
    for (auto &i : velocity) {
        double *__restrict v = &i[0];
        for (size_t j = 0; j < get_D(); j++)
            v[j] = (dis01(rand) - 0.5) * (get_max(j) - get_min(j)) * 0.1;
    }
}

void pso::strategy(std::mt19937 &rng, const size_t tid) {
    std::uniform_real_distribution<> dis01(0, 1);
    const std::vector<double> best = get_best_solution();
    for (const auto [start, end] : pop.get_chunks(tid)) {
        for (size_t i = start; i < end; i++) {
            double *__restrict p = pop.ind(i);
            double *__restrict v = &velocity[i][0];
            const double *__restrict bp = best_particle.ind(i);
            for (size_t j = 0; j < get_D(); j++) {
                const double r1 = dis01(rng);
                const double r2 = dis01(rng);
                v[j] = w * v[j] + c1 * r1 * (bp[j] - p[j]) + c2 * r2 * (best[j] - p[j]);
                p[j] += v[j];

                if (p[j] < get_min(j)) {
                    p[j] = get_min(j);
                    v[j] = 0;
                } else if (p[j] > get_max(j)) {
                    p[j] = get_max(j);
                    v[j] = 0;
                }
            }
        }
        async_eval(pop, start, end, tid);
    }
    sync_eval(pop, tid);
}

void pso::selection(const size_t tid) {
    for (const auto [start, end] : pop.get_chunks(tid))
        for (size_t i = start; i < end; i++)
            if (pop.fit(i) < best_particle.fit(i))
                best_particle.load(i, pop.ind(i), pop.fit(i));
}

void pso::best_particles(const size_t tid) {
    for (const auto [start, end] : pop.get_chunks(tid))
        for (size_t i = start; i < end; i++)
            best_particle.load(i, pop.ind(i), pop.fit(i));
}

void pso::main(std::mt19937 &rng, const size_t tid) {
    first_pop(pop, rng, tid);
    best_particles(tid);
    while (next_iteration()) {
        strategy(rng, tid);
        selection(tid);
    }
}
} // namespace ssce::rpsobc::algorithm
