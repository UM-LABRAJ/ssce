/**
 * @file        jde.hpp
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

#ifndef SSCE_RPSOBC_ALGORITHM_JDE_H
#define SSCE_RPSOBC_ALGORITHM_JDE_H

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::algorithm {
/**
 * @brief jDE: Adaptive Differential Evolution implementation.
 *
 * This class implements the jDE algorithm, which adapts the
 * weight F and crossover probability Cr for each
 * individual in the population.
 */
class jde final : public core::rpsobc::algorithm {
  public:
    /***
     * @brief Default constructor with sensible defaults.
     *
     * Constructs the algorithm and registers its static parameters.
     */
    jde() : algorithm("jDE", "Adaptive Differential Evolution"), Np(100), fun_strategy(nullptr) {
        add_info();
    }

    /**
     * @brief Copy constructor.
     */
    jde(const jde &j) : algorithm(j), Np(j.Np), strategy(j.strategy), fun_strategy(nullptr) {
        add_info();
    }

    /***
     * @brief Destructor.
     */
    ~jde() override = default;

    /***
     * @brief Create a polymorphic clone of this algorithm instance.
     */
    std::unique_ptr<core::algorithm> clone() const override { return std::make_unique<jde>(*this); }

    /***
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

  private:
    struct jde_t {
        double F, Cr;
    }; /**< jDE parameters per individual */
    size_t Np;                         /***< population size */
    core::rpsobc::population pop;      /***< main population */
    std::vector<jde_t> _pop;           /***< jDE parameters for main population */
    core::rpsobc::population trial;    /***< trial population */
    std::vector<jde_t> _trial;         /***< jDE parameters for trial population */
    std::vector<std::string> strategy; /***< DE strategy strings */
    void (jde::*fun_strategy)(std::mt19937 &rand, size_t tid); ///< strategy function

    void add_info();                                  /***< add algorithm info */
    void rand1(std::mt19937 &rng, size_t tid);        /**< DE/rand/1 strategy */
    void rand2(std::mt19937 &rng, size_t tid);        /**< DE/rand/2 strategy */
    void best1(std::mt19937 &rng, size_t tid);        /**< DE/best/1 strategy */
    void best2(std::mt19937 &rng, size_t tid);        /**< DE/best/2 strategy */
    void currentBest1(std::mt19937 &rng, size_t tid); /**< DE/current-to-best/1 strategy */
    void currentRand1(std::mt19937 &rng, size_t tid); /**< DE/current-to-rand/1 strategy */
    void selection(size_t tid);                       /**< selection step */

  protected:
    void init() override;                              /***< initialize algorithm */
    void main(std::mt19937 &rng, size_t tid) override; /**< main algorithm loop */
};

} // namespace ssce::rpsobc::algorithm

#endif // SSCE_RPSOBC_ALGORITHM_JDE_H
