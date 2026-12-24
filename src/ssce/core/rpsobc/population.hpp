/**
 * @file        population.hpp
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

#ifndef SSCE_CORE_RPSOBC_POPULATION_H
#define SSCE_CORE_RPSOBC_POPULATION_H

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ssce::core::rpsobc {

/**
 * @brief Simple container for a population of candidate solutions.
 *
 * The population stores parameter vectors in a single std::vector<double>
 * (row-major: individual i starts at data[i * D_]) and a parallel fitness vector.
 */
class population {
  public:
    /**
     * @brief The size of chunk.
     */
    struct chunk_t {
        size_t start{0}; ///< Starting index of the chunk (inclusive)
        size_t end{0};   ///< Ending index of the chunk (exclusive)
    };

    /**
     * @brief Default constructor creates an empty population (D_ == 0).
     */
    population() noexcept : D_(0), chunk_size(0) {}

    /**
     * @brief Construct a population with Np individuals each of dimensionality D.
     * @param Np Number of individuals.
     * @param D  Dimensionality of each individual.
     * @param chunk Chunk size for parallel operations.
     * @param num_threads  Number of threads for parallel operations.
     */
    void init(const size_t Np, const size_t D, const size_t chunk, const size_t num_threads) {
        reserve_data(Np, D);
        resize_data(Np, D);
        set_chunks(chunk, num_threads);
    }

    /**
     * @brief Copy constructor (defaulted).
     */
    population(const population &p) = default;

    /**
     * @brief Default destructor.
     */
    ~population() = default;

    /**
     * @brief return the capacity of the population (number of individuals that can be stored
     * without reallocation).
     * @return capacity of the population.
     */
    [[nodiscard]] size_t capacity() const noexcept { return fitness.capacity(); }

    /**
     * @brief Access element j of individual i (mutable).
     * @param i Individual index.
     * @param j Coordinate index.
     * @return Reference to the stored double.
     */
    double &ind(const size_t i, const size_t j) noexcept { return data[i * D_ + j]; }

    /**
     * @brief Access element j of individual i (read-only).
     */
    [[nodiscard]] double ind(const size_t i, const size_t j) const noexcept {
        return data[i * D_ + j];
    }

    /**
     * @brief Pointer to the beginning of individual i (mutable).
     */
    double *ind(const size_t i) noexcept { return data.data() + i * D_; }

    /**
     * @brief Pointer to the beginning of individual i (const).
     */
    [[nodiscard]] const double *ind(const size_t i) const noexcept { return data.data() + i * D_; }

    /**
     * @brief Mutable reference to fitness of individual i.
     */
    double &fit(const size_t i) noexcept { return fitness[i]; }

    /**
     * @brief Read-only reference to fitness of individual i.
     */
    [[nodiscard]] const double &fit(const size_t i) const noexcept { return fitness[i]; }

    /**
     * @brief Pointer to the fitness array (mutable).
     */
    double *fit() noexcept { return fitness.data(); }

    /**
     * @brief Pointer to the fitness array (const).
     */
    [[nodiscard]] const double *fit() const noexcept { return fitness.data(); }

    /**
     * @brief Number of individuals in the population.
     */
    [[nodiscard]] size_t size() const noexcept { return fitness.size(); }

    /**
     * @brief Dimensionality of each individual.
     */
    [[nodiscard]] size_t get_D() const noexcept { return D_; }

    /**
     * @brief Get the chunks for parallel operations.
     * @return  Vector of chunks, where each chunk is a pair of start and end indices (start
     * inclusive, end exclusive) for a subset of individuals. The reference is valid until the size
     * of the population changes.
     */
    [[nodiscard]] const std::vector<chunk_t> &get_chunks(const size_t tid) const noexcept {
        return chunks[tid];
    }

    /**
     * @brief Load an individual's parameters from a raw array and set its fitness.
     * @param i Index of the individual to load.
     * @param p Pointer to an array of at least D doubles.
     * @param f Fitness value to set for the individual.
     */
    void load(const size_t i, const double p[], const double f) {
        if (i >= fitness.size())
            throw std::runtime_error("population load failed");
        std::copy_n(p, D_, data.data() + i * D_);
        fitness[i] = f;
    }

    /**
     * @brief Erase the individual at index n by moving the last individual into its place.
     * @param n Index of the individual to erase.
     *
     * If n is out of range or the population is empty this is a no-op. This
     * method keeps the container compact but does not preserve order.
     */
    void erase_solution(size_t n);

    /**
     * @brief Erase the N worst individuals by fitness (greater fitness = worse).
     * @param N Number of worst individuals to erase.
     *
     * This routine does not preserve the original order of survivors. Complexity
     * is O(N * size()).
     */
    void erase_worst(size_t N);

    /**
     * @brief Erase the N worst individuals while preserving the order of survivors.
     * @param N Number of worst individuals to erase.
     */
    void erase_worst_keep_order(size_t N);

    /**
     * @brief Increase the population by n uninitialized individuals.
     * @param n Number of individuals to add.
     */
    void add(size_t n);

    /**
     * @brief Load an individual's parameters from a std::vector and set its fitness.
     * @param i Index of the individual to load.
     * @param p Vector containing at least D elements.
     * @param f Fitness value to set for the individual.
     */
    void load(const size_t i, const std::vector<double> &p, const double f) {
        std::ranges::copy(p, data.data() + i * D_);
        fitness[i] = f;
    }

    /**
     * @brief Overwrite all fitness values with a value that is never a valid result.
     *
     * Used in tests before an evaluation, so that values the evaluator does not write are
     * detected. The largest double is used instead of NaN, because -Ofast allows the compiler to
     * assume that NaN does not occur.
     */
    void invalidate_fitness() noexcept {
        std::ranges::fill(fitness, std::numeric_limits<double>::max());
    }

    /**
     * @brief Check if the fitness values in this population are approximately equal to those in
     * another population within a given index range. NaN and infinite values never match.
     * @param pop Population to compare with.
     * @param start Starting index of the range to compare (inclusive).
     * @param end Ending index of the range to compare (exclusive).
     * @return true if fitness values are approximately equal within the specified range, false
     * otherwise.
     */
    [[nodiscard]] bool app_equal(const population &pop, size_t start = 0, size_t end = 0) const;

    /**
     * @brief Replace the most similar individual in the population with a new solution.
     * @param sol New solution vector of size D.
     * @param fitness Fitness value of the new solution.
     * @return  Index of the replaced individual.
     */
    size_t replace_most_similar(const std::vector<double> &sol, double fitness);

    /**
     * @brief Resize the population to Np individuals of dimensionality D.
     * @param Np New population size.
     * @param D  New dimensionality.
     *
     * Sets the dimensionality and changes size() to Np. When growing, capacity is reserved first
     * (existing individuals are preserved); when shrinking, individuals with index >= Np are
     * dropped. Chunks are recomputed for the new size.
     */
    void resize(size_t Np, size_t D);

  private:
    /**
     * @brief Reserve the population to Np individuals of dimensionality D.
     * @param Np population size.
     * @param D  New capacity dimensionality.
     *
     * This function sets the capacity for the underlying storage. If the current size is smaller
     * than the new capacity, existing data will be preserved. If the current size is larger, this
     * is a no-op. This function sets the capacity but does not change the size of the population.
     */
    void reserve_data(const size_t Np, const size_t D) {
        data.reserve(Np * D);
        fitness.reserve(Np);
    }

    /**
     * @brief Set up the chunks for parallel operations based on the current population size, chunk
     * size and number of threads.
     * @param chunk  Size of each chunk (number of individuals per chunk).
     * @param num_threads Number of threads to divide the population into.
     */
    void set_chunks(size_t chunk, size_t num_threads);

    /**
     * @brief Resize the population to Np individuals of dimensionality D.
     * @param Np New population size.
     * @param D  New dimensionality.
     */
    void resize_data(size_t Np, size_t D);

    size_t D_;                //> Dimensionality of each individual (number of parameters).
    std::vector<double> data; //> Flat vector storing the parameters of all individuals in row-major
                              // order (size Np * D).
    std::vector<double> fitness; //> Vector storing the fitness values of all individuals (size Np).
    std::vector<std::vector<chunk_t>> chunks; //> Precomputed chunks for parallel operations, where
                                              // chunks[tid] is a vector of chunk_t for thread tid.
    size_t chunk_size; //> Size of each chunk (number of individuals per chunk) used for parallel
                       // operations.
};

} // namespace ssce::core::rpsobc

#endif // SSCE_CORE_RPSOBC_POPULATION_H
