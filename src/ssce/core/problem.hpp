/**
 * @file        problem.hpp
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

#ifndef SSCE_CORE_PROBLEM_H
#define SSCE_CORE_PROBLEM_H

#include "interface.hpp"
#include <string>
#include <utility>

namespace ssce::core {
class algorithm;

/**
 * @brief Generic problem interface used by SSCE framework.
 *
 * Provides methods for cloning, testing, benchmarking and managing
 * problem dimensionality (D). Implementations must provide `clone`,
 * `test`, `benchmark` and `finalize`.
 */
class problem : public interface {
  public:
    /**
     * @brief Data for a single run.
     * - run: run number
     * - prob: problem instance for this run
     * - alg: algorithm instance for this run
     * - label: human-readable label
     */
    struct run_t {
        /** @brief Run number */
        size_t run{};
        std::unique_ptr<problem> prob;  ///< Problem instance for this run
        std::unique_ptr<algorithm> alg; ///< Algorithm instance for this run
        std::string label; ///< Human-readable label for this run (e.g., "Run 1", "Seed 42", etc.)
        nlohmann::json j_label; ///< JSON-serializable label
    };

#ifdef SSCE_CUDA_VERSION
    /// @brief GPU evaluation modes for CUDA evaluator.
    enum class gpu_mode_t { thread, warp, block };

    /// @brief Convert gpu_mode_t to string for display/logging.
    static std::string gpu_mode_to_string(gpu_mode_t mode) {
        switch (mode) {
        case gpu_mode_t::thread:
            return "thread";
        case gpu_mode_t::warp:
            return "warp";
        case gpu_mode_t::block:
            return "block";
        default:
            throw std::runtime_error("Unknown evaluation mode");
        }
    }
#endif

    /**
     * @brief Construct a problem with given name, type and description.
     * @param name Human-readable name of the problem instance.
     * @param type Problem type identifier string.
     * @param desc Description of the problem.
     */
    problem(const std::string &name, std::string type, std::string desc)
        : interface(name), type(std::move(type)), desc(std::move(desc)), D_(10) {
        add_info();
    }

    /**
     * @brief Copy constructor.
     * @param p Source problem instance to copy from.
     */
    problem(const problem &p)
        : interface(p.get_name()), type(p.type), desc(p.desc), D_(p.D_), chunk(p.chunk)
#ifdef SSCE_CUDA_VERSION
          ,
          evaluator(p.evaluator), cuda_mode(p.cuda_mode), gpu_mode(p.gpu_mode), gpus(p.gpus)
#endif
    {
        add_info();
    }

    /**
     * @brief Virtual destructor.
     */
    ~problem() override = default;

    /**
     * @brief Create a polymorphic copy of the concrete problem.
     * @return unique_ptr to a new problem instance (caller takes ownership)
     */
    [[nodiscard]] virtual std::unique_ptr<problem> clone() const = 0;

    /**
     * @brief Prepare benchmark runs for the given algorithm.
     * @param alg shared_ptr to the algorithm to benchmark
     * @param to_do vector that will be appended with run_t entries
     */
    virtual void benchmark([[maybe_unused]] std::shared_ptr<algorithm> alg,
                           [[maybe_unused]] std::vector<run_t> &to_do) const {};

    /**
     * @brief Get the problem type identifier.
     * @return string containing the problem type
     */
    [[nodiscard]] std::string get_type() const { return type; }

    /**
     * @brief Get problem description.
     * @return description string
     */
    [[nodiscard]] std::string get_desc() const { return desc; }

    /**
     * @brief Get the dimension D used by the problem (number of variables).
     * @return the dimension D
     */
    [[nodiscard]] size_t get_D() const { return D_; }

    /**
     * @brief Set the problem dimension D.
     * @param D new dimensionality
     */
    void set_D(const size_t D) { D_ = D; }

    /**
     * @brief Optional initialization step (CUDA init performed if enabled).
     */
    virtual void init() {
#ifdef SSCE_CUDA_VERSION
        if (cuda_mode == "thread")
            gpu_mode = gpu_mode_t::thread;
        else if (cuda_mode == "warp")
            gpu_mode = gpu_mode_t::warp;
        else if (cuda_mode == "block")
            gpu_mode = gpu_mode_t::block;
        else
            throw std::runtime_error(std::string("Unknown evaluation mode: ") + cuda_mode);
#endif
    };

    /**
     * @brief Finalize/cleanup resources used by the problem.
     */
    virtual void finalize() {};

    /**
     * @brief Run internal tests to verify correctness of the problem implementation.
     * @return  true if tests passed, false otherwise (default: false)
     */
    virtual bool test() const { return false; }

    /**
     * @brief Get the chunk size for evaluation pipeline.
     * @return Chunk size (0 = auto)
     */
    [[nodiscard]] size_t get_chunk() const { return chunk; }

#ifdef SSCE_CUDA_VERSION
    /**
     *  @brief CUDA-specific initialization for the problem instance on the given device.
     *  @param device_id CUDA device index to initialize for.
     */
    virtual void cuda_init(const size_t device_id) {
        cuda_assert(cudaSetDevice(static_cast<int>(device_id)));
    }

    /**
     * @brief Free device buffers. Errors are ignored, so it can be called from destructors.
     * @param buffers Pointers to device memory, indexed by CUDA device; nullptr if not allocated.
     */
    template <typename T> static void cuda_free(std::vector<T *> &buffers) noexcept {
        for (size_t d = 0; d < buffers.size(); d++) {
            if (buffers[d] == nullptr)
                continue;
            cudaSetDevice(static_cast<int>(d));
            cudaFree(buffers[d]);
            buffers[d] = nullptr;
        }
    }

    /**
     * @brief Get the GPU evaluation mode for CUDA evaluation.
     * @return GPU evaluation mode (thread, warp, block)
     */
    [[nodiscard]] gpu_mode_t get_gpu_mode() const { return gpu_mode; }

    /**
     * @brief Set the GPU evaluation mode for CUDA evaluation.
     * @param mode  GPU evaluation mode to use (thread, warp, block)
     */
    void set_gpu_mode(const gpu_mode_t mode) {
        gpu_mode = mode;
        cuda_mode = gpu_mode_to_string(mode); // init() sets gpu_mode from cuda_mode.
    }

    /**
     * @brief Get the list of GPU indices to use for CUDA evaluation.
     * @return Vector of GPU indices (empty means auto-select all available GPUs)
     */
    [[nodiscard]] std::vector<size_t> get_gpus() const { return gpus; }

#endif
    /**
     * @brief Register command-line options for the problem, including evaluator type, chunk size,
     * and CUDA-specific options if enabled.
     * @param options cxxopts::Options instance to register options.
     */
    void register_options([[maybe_unused]] cxxopts::Options &options) override {
#ifdef SSCE_CUDA_VERSION
        add_option(options, "eval", "Evaluator: cpu | cuda", evaluator, std::string("cpu"));
        add_option(options, "chunk", "Chunk size for evaluation pipeline (0 = auto)", chunk,
                   std::string("0"));
        add_option(options, "cudaMode", "CUDA evaluation mode: block | thread | warp ", cuda_mode,
                   "block");
        add_option(options, "gpus", "Comma-separated GPU indices to use (e.g. 0,2). Default: all",
                   gpus, {});
#endif
    }

    /**
     * @brief Set the evaluator backend to use for this problem (e.g., "cpu", "cuda").
     * @param eval  Evaluator backend identifier string (e.g., "cpu", "cuda").
     */
    void set_evaluator(const std::string &eval) { this->evaluator = eval; }

    /**
     * @brief Get the evaluator backend identifier string for this problem.
     * @return Evaluator backend identifier (e.g., "cpu", "cuda").
     */
    [[nodiscard]] std::string get_evaluator() const { return evaluator; }

  protected:
    /**
     * @brief Register command-line option for D (dimension).
     * @param options cxxopts::Options instance to add the option to
     * @param def default string value
     */
    void register_D(cxxopts::Options &options, const std::string &def) {
        add_option(options, "D,dim", "Dimension of the problem", D_, def);
    }

  private:
    std::string type;              ///< Problem type identifier
    std::string desc;              ///< Problem description
    size_t D_;                     ///< Problem dimensionality
    size_t chunk = 0;              ///> Chunk size for evaluation pipeline (0 = auto)
    std::string evaluator = "cpu"; ///> Evaluator backend to use (cpu, cuda)

#ifdef SSCE_CUDA_VERSION
    std::string cuda_mode = "block";         ///> GPU string evaluation mode
    gpu_mode_t gpu_mode = gpu_mode_t::block; ///> GPU evaluation mode enum
    std::vector<size_t> gpus{};              ///< Explicit GPU indices from --gpus (empty = auto)
#endif

    /**
     * @brief Add static info entries for description and type.
     */
    void add_info() {
        interface::add_info("description", desc);
        interface::add_info("type", type);
    }
};
} // namespace ssce::core

#endif // SSCE_CORE_PROBLEM_H
