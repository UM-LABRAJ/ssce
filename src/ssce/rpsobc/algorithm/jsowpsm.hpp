/**
 * @file        jsowpsm.hpp
 * @author      Original: Ryoji Tanabe; Modifications: Jan Popič (jan.popic1@um.si),
 * Borko Bošković and Janez Brest
 * @date        Original: 2014; Modifications: 2026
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

#ifndef SSCE_RPSOBC_ALGORITHM_JSOWPSM_H
#define SSCE_RPSOBC_ALGORITHM_JSOWPSM_H

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::algorithm {

/**
 * @class jsowpsm
 * @brief jsowpsm: Algorithm jSOwPSM - jSO with pbest selection mechanism
 */
class jsowpsm final : public core::rpsobc::algorithm {
  public:
    /**
     * @brief Default constructor with sensible defaults.
     *
     * Constructs the algorithm and registers its static parameters.
     */
    jsowpsm()
        : algorithm("jSOwPSM", "Algorithm jSOwPSM - jSO with pbest selection mechanism"),
          memory_size(5), arc_rate(1), g_best_rate(0.25), RADIUS(100), PSM_CUTOFF(1.0),
          P_PERCENT(0.8) { // jSO
        parameters();
    }

    /**
     * @brief Constructs a jsowpsm instance by copying another instance.
     * @param j Source instance to copy from.
     */
    jsowpsm(const jsowpsm &j)
        : algorithm(j), memory_size(j.memory_size), arc_rate(j.arc_rate),
          g_best_rate(j.g_best_rate), RADIUS(j.RADIUS), PSM_CUTOFF(j.PSM_CUTOFF),
          P_PERCENT(j.P_PERCENT) {
        parameters();
    }

    /***
     * @brief Destructor.
     */
    ~jsowpsm() override = default;

    /***
     * @brief Create a polymorphic clone of this algorithm instance.
     */
    std::unique_ptr<ssce::core::algorithm> clone() const override {
        return std::make_unique<jsowpsm>(*this);
    }

    /***
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

  private:
    int64_t max_Np;     /***< maximum population size */
    size_t memory_size; /***< size of the memory for SF and CR */
    double arc_rate;    /***< archive size rate */
    double best_rate;   /***< rate of the best individuals to select pbest from */
    double g_best_rate; /***< global rate of best for initialization */
    double RADIUS;      /***< jSOwPSM - Radius for closeness criterion of pbest selection */
    double PSM_CUTOFF;  /***< jSOwPSM - Cutoff (as portion of NFES) of PSM mechanism*/
    double P_PERCENT;   /***< jSOwPSM - Percentage of base p_num to use*/

    size_t arc_ind_count;                     /***< number of individuals in the archive */
    size_t memory_pos;                        /***< current position in the memory */
    core::rpsobc::population pop;             /***< main population */
    core::rpsobc::population children;        /***< children population */
    std::vector<std::vector<double>> archive; /***< archive of individuals */
    std::vector<double> success_sf;           /***< successful scaling factors */
    std::vector<double> success_cr;           /***< successful crossover rates */
    std::vector<double> dif_fitness; /***< fitness differences for successful individuals */
    std::vector<double> pop_sf;      /***< scaling factors for the population */
    std::vector<double> pop_cr;      /***< crossover rates for the population */
    std::vector<double> memory_sf;   /***< memory of scaling factors */
    std::vector<double> memory_cr;   /***< memory of crossover rates */
    std::vector<size_t> sorted_idx;  /***< sorted indices of the population */

    /***
     * @brief Initialize algorithm parameters and results/logs.
     */
    void parameters();

    /***
     * @brief Sort population by fitness and store sorted indices.
     */
    void sort();

    /***
     * @brief Calculate distance between two vectors.
     */
    double euclidian_distance(const double *, const double *);

    /***
     * @brief Generate children population using jSO strategy.
     */
    void current_to_pbest_archive(std::mt19937 &rng, size_t tid);

    /***
     * @brief Perform selection between current population and children.
     */
    void selection(std::mt19937 &rng);

    /***
     * @brief Update memory of successful SF and CR values.
     */
    void update_memory();

    /***
     * @brief Reduce population size according to jSO strategy.
     */
    void reduce_population();

  protected:
    /***
     * @brief Initialize algorithm state before the run.
     */
    void init() override;

    /**
     * @brief Main algorithm loop executed in each iteration.
     * @param rng   thread-local random number generator
     * @param tid   thread id for parallel execution
     */
    void main(std::mt19937 &rng, size_t tid) override;
};

} // namespace ssce::rpsobc::algorithm

#endif // SSCE_RPSOBC_ALGORITHM_JSOWPSM_H
