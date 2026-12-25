/**
 * @file        de2.hpp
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

#ifndef SSCE_RPSOBC_ALGORITHM_DE2_H
#define SSCE_RPSOBC_ALGORITHM_DE2_H

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/population.hpp"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ssce::rpsobc::algorithm {
/**
 * @brief Differential Evolution implementation (several strategies).
 *
 * This class implements multiple DE strategies (rand/1/bin, rand/2/bin,
 * best/1/bin, best/2/bin, current-to-best/1/bin, current-to-rand/1/bin).
 * It uses the core rpsobc algorithm infrastructure for population handling,
 * evaluation dispatch (CPU/CUDA) and optional MPI synchronization.
 */
class de2 final : public core::rpsobc::algorithm {
  public:
    /**
     * @brief Default constructor with sensible defaults.
     *
     * Constructs the algorithm and registers its static parameters.
     */
    de2() : algorithm("DE2", "Simplified Differential Evolution"), Np(100), F(0.5), Cr(0.9) {
        add_info();
    }

    /**
     * @brief Copy constructor.
     */
    de2(const de2 &d) : algorithm(d), Np(d.Np), F(d.F), Cr(d.Cr), strategy(d.strategy) {
        add_info();
    }

    /**
     * @brief Destructor.
     */
    ~de2() override = default;

    /**
     * @brief Create a polymorphic clone of this algorithm instance.
     */
    std::unique_ptr<core::algorithm> clone() const override { return std::make_unique<de2>(*this); }

    /**
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

  private:
    size_t Np;                         ///< population size
    double F;                          ///< differential weight
    double Cr;                         ///< crossover probability
    core::rpsobc::population pop;      ///< current population
    core::rpsobc::population trial;    ///< trial population used during mutation/crossover
    std::vector<std::string> strategy; ///< selected strategy name(s)
    void (de2::*fun_strategy)(std::mt19937 &rand, size_t tid); ///< strategy function

    /**
     * @brief Register static info entries for the algorithm.
     */
    void add_info();

    /**
     * @brief Algorithm initialization called before the run.
     */

    void rand1(std::mt19937 &rng, size_t tid);        /*** Random/1 strategy */
    void rand2(std::mt19937 &rng, size_t tid);        /*** Random/2 strategy */
    void best1(std::mt19937 &rng, size_t tid);        /*** Best/1 strategy */
    void best2(std::mt19937 &rng, size_t tid);        /*** Best/2 strategy */
    void currentBest1(std::mt19937 &rng, size_t tid); /*** Current-to-best/1 strategy */
    void currentRand1(std::mt19937 &rng, size_t tid); /*** Current-to-rand/1 strategy */
    void selection(size_t tid); /*** Selection step between current and trial populations */

  protected:
    /**
     *  @brief Initialize the algorithm before the main loop.
     */
    void init() override;

    /**
     * @brief Main algorithm loop executed by each thread.
     * @param rng   thread-local random number generator
     * @param tid   thread id for parallel execution
     */

    void main(std::mt19937 &rng, size_t tid) override; /*** Main algorithm loop **/
};

} // namespace ssce::rpsobc::algorithm

#endif // SSCE_RPSOBC_ALGORITHM_DE2_H
