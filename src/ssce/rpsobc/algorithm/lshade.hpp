/**
 * @file        lshade.hpp
 * @author      Original: Ryoji Tanabe; Modifications: Borko Bošković (borko.boskovic@um.si)
 * @date        Original: 2014; Modifications: 2026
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

#ifndef SSCE_RPSOBC_ALGORITHM_LSHADE_H
#define SSCE_RPSOBC_ALGORITHM_LSHADE_H

#include "ssce/core/rpsobc/algorithm.hpp"
#include "ssce/core/rpsobc/population.hpp"

namespace ssce::rpsobc::algorithm {
/**
 * @brief L-SHADE: SHADE Using Linear Population Size Reduction.
 *
 * This class implements the L-SHADE algorithm, which extends SHADE
 * with a linear population size reduction strategy to improve convergence.
 */
class lshade final : public core::rpsobc::algorithm {
  public:
    /***
     * @brief Default constructor with sensible defaults.
     *
     * Constructs the algorithm and registers its static parameters.
     */
    lshade()
        : algorithm("L-SHADE", "SHADE Using Linear Population Size Reduction"), memory_size(6),
          arc_rate(2.6), best_rate(0.11) {
        parameters();
    }

    /**
     * @brief Copy constructor.
     */
    lshade(const lshade &l)
        : algorithm(l), memory_size(l.memory_size), arc_rate(l.arc_rate), best_rate(l.best_rate) {
        parameters();
    }

    /***
     * @brief Destructor.
     */
    ~lshade() override = default;

    /***
     * @brief Create a polymorphic clone of this algorithm instance.
     */
    std::unique_ptr<core::algorithm> clone() const override {
        return std::make_unique<lshade>(*this);
    }

    /***
     * @brief Register command-line / configuration options.
     */
    void register_options(cxxopts::Options &options) override;

  private:
    int64_t max_Np;                    /***< maximum population size */
    size_t memory_size;                /***< size of the memory for SF and CR */
    double arc_rate;                   /***< archive size rate */
    double best_rate;                  /***< rate of the best individuals to select pbest from */
    size_t arc_ind_count;              /***< number of individuals in the archive */
    size_t memory_pos;                 /***< current position in the memory arrays */
    core::rpsobc::population pop;      /***< main population */
    core::rpsobc::population children; /***< children population */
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
     * @brief Register static info entries for the algorithm.
     */
    void parameters();

    /***
     * @brief Sort population based on fitness values.
     */
    void sort();

    /***
     * @brief Generate offspring using current-to-pbest/1 strategy with archive.
     */
    void current_to_pbest_archive(std::mt19937 &rng, size_t tid);

    /***
     * @brief Select individuals for the next generation.
     */
    void selection(std::mt19937 &rng);

    /***
     * @brief Update memory of successful SF and CR values.
     */
    void update_memory();

    /***
     * @brief Reduce population size linearly over time.
     */
    void reduce_population();

  protected:
    /***
     * @brief Algorithm initialization called before the run.
     */
    void init() override;

    /***
     * @brief Main algorithm loop executed in each iteration.
     * @param rng   thread-local random number generator
     * @param tid   thread id for parallel execution
     */
    void main(std::mt19937 &rng, size_t tid) override;
};
} // namespace ssce::rpsobc::algorithm

#endif // SSCE_RPSOBC_ALGORITHM_LSHADE_H
