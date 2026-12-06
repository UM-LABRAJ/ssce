/**
 * @file        pso.hpp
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

#ifndef SSCE_RPSOBC_ALGORITHM_PSO_H
#define SSCE_RPSOBC_ALGORITHM_PSO_H

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::algorithm {

/**
 * @brief Particle Swarm Optimization (PSO) implementation.
 *
 * This class implements the Particle Swarm Optimization algorithm,
 * utilizing the core rpsobc algorithm infrastructure for population
 * handling, evaluation dispatch (CPU/CUDA) and optional MPI synchronization.
 */
class pso final : public core::rpsobc::algorithm {
  public:
    /***
     * @brief Default constructor with sensible defaults.
     *
     * Constructs the algorithm and registers its static parameters.
     */
    pso()
        : algorithm("PSO", "Particle Swarm Optimization"), Np(50), w(0.729), c1(1.49445),
          c2(1.49445) {
        parameters();
    }

    /**
     * @brief Copy constructor.
     */
    pso(const pso &p) : algorithm(p), Np(p.Np), w(p.w), c1(p.c1), c2(p.c2) { parameters(); }

    /***
     * @brief Destructor.
     */
    ~pso() override = default;

    /***
     * @brief Create a polymorphic clone of this algorithm instance.
     */
    std::unique_ptr<core::algorithm> clone() const override { return std::make_unique<pso>(*this); }

    /***
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

  private:
    size_t Np;                                 /***< population size */
    double w;                                  /***< inertia weight */
    double c1;                                 /***< cognitive coefficient */
    double c2;                                 /***< social coefficient */
    core::rpsobc::population pop;              /***< main population */
    std::vector<std::vector<double>> velocity; /***< particle velocities */
    core::rpsobc::population best_particle;    /***< best positions found by particles */

    /**
     * @brief Initialize algorithm parameters and data structures.
     */
    void parameters();

    /**
     * @brief Update particle velocities and positions.
     */
    void strategy(std::mt19937 &rng, size_t tid);

    /***
     * @brief Update best known positions for each particle.
     */
    void selection(size_t tid);

    /**
     * @brief Update global best known position from particles.
     */
    void best_particles(size_t tid);

  protected:
    /**
     * @brief Initialize the algorithm before the main loop.
     */
    void init() override;

    /**
     * @brief Main algorithm loop executed by each thread.
     * @param rng   thread-local random number generator
     * @param tid   thread id for parallel execution
     */
    void main(std::mt19937 &rng, size_t tid) override;
};

} // namespace ssce::rpsobc::algorithm

#endif // SSCE_RPSOBC_ALGORITHM_PSO_H
