/**
 * @author      Borko Bošković
 * @file        interface.hpp (borko.boskovic@um.si)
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
 *  You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef SSCE_CORE_INTERFACE_H
#define SSCE_CORE_INTERFACE_H

#include <atomic>
#include <cxxopts.hpp>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef SSCE_CUDA_VERSION
#include <cuda_runtime_api.h>
#endif

namespace ssce::core {
/**
 * @brief Base interface class for components exposing options, info and results.
 *
 * This class provides a small registry for command-line options (via cxxopts),
 * informational key/value pairs, runtime logs and results which can be
 * serialized to JSON (nlohmann::json).
 */
class interface {
  public:
    /**
     * @brief Simple inclusive bound structure.
     */
    struct bound_t {
        size_t start; ///< Inclusive start index for partitioning
        size_t end;   ///< Inclusive end index for partitioning
    };

    /**
     * @brief Construct an interface with a given name.
     *
     * @param name Human-readable name used for option grouping and info.
     */
    explicit interface(const std::string &name) : name(name) { add_info("name", name); }

    /**
     * @brief Copy constructor.
     *
     * Copies name and precision from another interface and re-initializes
     * add_info (info list) for the new instance.
     *
     * @param i Source interface to copy from.
     */
    interface(const interface &i) : name(i.name), precision_(i.precision_) {
        add_info("name", name);
    }

    /**
     * @brief Virtual destructor to allow proper cleanup in derived classes.
     */
    virtual ~interface() = default;

    /**
     * @brief Add a command-line option and register it for JSON export.
     *
     * The option is registered with the provided cxxopts::Options instance
     * under the current interface's name (option group). The variable
     * referenced by `var` will be updated by cxxopts when options are parsed.
     *
     * @tparam T Type of the variable that will hold the option value.
     * @param options Reference to the cxxopts::Options used to declare the option.
     * @param op_name Option name string (can include a short/long form separated by a comma).
     * @param desc Human-readable description for help output.
     * @param var Reference to the variable that should receive the parsed value.
     * @param def Default value as string (optional).
     */
    template <typename T>
    void add_option(cxxopts::Options &options, const std::string &op_name, const std::string &desc,
                    T &var, const std::string def = "") {
        auto value = cxxopts::value<T>(var);
        value->default_value(def);
        options.add_options(this->name)(op_name, desc, value);
        const size_t pos = op_name.find(',');
        std::string n =
            (pos == std::string::npos) ? op_name : op_name.substr(pos + 1, op_name.size());
        option_list.push_back({n, [&var]() { return var; },
                               [&var](const std::string &s) { from_string(s, var); }, value});
    }

    /**
     * @brief Set the default value for a previously added option.
     *
     * Finds an option by name and sets its default value used by cxxopts.
     *
     * @param op_name Option name (long name as stored in the registry).
     * @param def Default value string to assign.
     * @throws std::runtime_error if the option is not found.
     */
    void set_default(const std::string &op_name, const std::string &def) const {
        bool found = false;
        for (const auto &p : option_list) {
            if (p.name == op_name) {
                p.value->default_value(def);
                found = true;
                break;
            }
        }
        if (!found)
            throw std::runtime_error("Unknown option: " + op_name);
    }

    /**
     * @brief Add a static informational key/value pair.
     *
     * The information is exposed via json_info() and print_info().
     *
     * @param key Key name for the info entry.
     * @param value String value associated with the key.
     */
    void add_info(const std::string &key, const std::string &value) {
        info_list.emplace_back(key, value);
    }

    /**
     * @brief Register a runtime variable as a log entry.
     *
     * The provided variable will be captured by reference and its value
     * will be exported to JSON each time get_json_log() is called.
     *
     * @tparam T Type of the variable to log.
     * @param key Name to use in the JSON output.
     * @param var Reference to the variable to capture.
     */
    template <typename T> void add_log(const std::string &key, T &var) {
        log_list.emplace_back(register_t{key, [&var]() { return var; }, nullptr, nullptr});
    }

    /**
     * @brief Register a variable to be reported as a final result.
     *
     * Similar to add_log() but intended for final results which are
     * returned by get_result(). The variable is captured by reference.
     *
     * @tparam T Type of the result variable.
     * @param key Name to use in the JSON output.
     * @param var Reference to the variable to capture.
     */
    template <typename T> void add_result(const std::string &key, T &var) {
        result_list.emplace_back(register_t{key, [&var]() { return var; }, nullptr, nullptr});
    }

    /**
     * @brief Collect current log values into a JSON object.
     *
     * @return nlohmann::json Object with all registered log entries.
     */
    [[nodiscard]] nlohmann::json get_json_log() const {
        nlohmann::json r;
        for (const auto &l : log_list)
            r[l.name] = l.get_json();
        return r;
    }

    /**
     * @brief Collect result values into a JSON object.
     *
     * @return nlohmann::json Object with all registered results.
     */
    [[nodiscard]] nlohmann::json get_result() const {
        nlohmann::json r;
        for (const auto &l : result_list)
            r[l.name] = l.get_json();
        return r;
    }

    /**
     * @brief Get stored informational key/value pairs as JSON.
     *
     * @return nlohmann::json JSON object mapping info keys to values.
     */
    [[nodiscard]] nlohmann::json json_info() const {
        nlohmann::json r;
        for (const auto &[fst, snd] : info_list)
            r[fst] = snd;
        return r;
    }

    /**
     * @brief Export registered options and their metadata as JSON.
     *
     * @return nlohmann::json JSON object containing options (name -> value/metadata).
     */
    [[nodiscard]] nlohmann::json json_options() const {
        nlohmann::json r;
        for (const auto &p : option_list)
            r[p.name] = p.get_json();
        return r;
    }

    /**
     * @brief Print informational key/value pairs to stdout in a readable form.
     *
     * The default implementation prints the interface name and each info entry.
     * Subclasses may override to provide additional output.
     */
    virtual void print_info() {
        // Respect configured precision when printing numeric values
        std::cout << std::left << name << " information:" << std::endl;
        std::cout << std::setprecision(static_cast<int>(precision_));
        for (const auto &[fst, snd] : info_list)
            std::cout << "  " << std::setw(20) << fst << snd << std::endl;
        std::cout << std::endl;
    }

    /**
     * @brief Get the human-readable name of the interface.
     *
     * @return std::string Name assigned at construction.
     */
    [[nodiscard]] std::string get_name() const { return name; }

    /**
     * @brief Set number of digits used when printing numeric values (precision).
     *
     * @param precision Number of digits of precision to use.
     */
    void set_precision(const size_t precision) { precision_ = precision; }

    /**
     * @brief Set an option value by name from a string representation.
     *
     * Finds a registered option and uses its setter to parse and assign the
     * provided string value.
     *
     * @param opt_name Option name to set.
     * @param value String representation of the value to assign.
     * @throws std::invalid_argument if the option name is not registered.
     */
    void set_option(const std::string &opt_name, const std::string &value) const {
        bool found = false;
        for (const auto &p : option_list) {
            if (p.name == opt_name) {
                p.set_value(value);
                found = true;
                break;
            }
        }
        if (!found)
            throw std::invalid_argument("Invalid argument: " + opt_name);
    }

    /**
     * @brief Register command-line options for this interface.
     *
     * Subclasses must implement this method to declare their specific
     * command-line options using the provided cxxopts::Options object.
     *
     * @param options Reference to a cxxopts::Options instance to register options with.
     */
    virtual void register_options(cxxopts::Options &options) = 0;

#ifdef SSCE_CUDA_VERSION
    /**
     * @brief Check CUDA runtime calls and convert errors to exceptions.
     *
     * If the CUDA call returned an error code, this throws a runtime_error
     * with the CUDA error string and source location. If `abort` is true this
     * will call exit after reporting the error.
     *
     * @param code CUDA error code to check.
     * @param file Source file where the check is performed.
     * @param line Source line where the check is performed.
     * @param abort If true exit the process after reporting the error.
     */
    static void c_assert(const cudaError_t code, const char *file, const int line,
                         const bool abort = true) {
        if (code != cudaSuccess) {
            const std::string msg = "CUDA assert: " + std::string(cudaGetErrorString(code)) + " " +
                                    std::string(file) + " " + std::to_string(line);
            if (abort) {
                std::cerr << msg << std::endl;
                std::abort();
            }
            throw std::runtime_error(msg);
        }
    }

#define cuda_assert(ans)                                                                           \
    {                                                                                              \
        c_assert((ans), __FILE__, __LINE__);                                                       \
    }
#endif

  protected:
    /**
     * @brief Global flag indicating whether an error occurred in any interface.
     */
    inline static std::atomic<bool> error_occurred{false};
    const std::string name; /**< Interface name used for grouping and display */

  private:
    /**
     * @brief Internal structure used to register options, logs and results.
     */
    struct register_t {
        std::string name;                         /**< Name of the registered entry */
        std::function<nlohmann::json()> get_json; /**< Getter producing JSON for the entry */
        std::function<void(const std::string &)> set_value; /**< Setter accepting a string */
        std::shared_ptr<cxxopts::Value> value; /**< Underlying cxxopts value container */
    };

    size_t precision_{6};                /**< Printing precision for numeric values */
    std::vector<register_t> option_list; /**< Registered command-line options */
    std::vector<std::pair<std::string, std::string>> info_list; /**< Static info key/value pairs */
    std::vector<register_t> result_list; /**< Registered results to be exported */
    std::vector<register_t> log_list;    /**< Registered runtime logs to be exported */

    /**
     * @brief Reject negative values of unsigned types, which operator>> would wrap around.
     * @tparam T Type of the variable to be assigned.
     * @param s String representation of the value.
     * @throws std::invalid_argument if T is unsigned and the value is negative.
     */
    template <typename T> static void reject_negative(const std::string &s) {
        if constexpr (std::is_unsigned_v<T>) {
            const size_t first = s.find_first_not_of(" \t\n\r");
            if (first != std::string::npos && s[first] == '-')
                throw std::invalid_argument("Value must not be negative: " + s);
        }
    }

    /**
     * @brief Parse a scalar value from string into a variable.
     *
     * Generic parsing using operator>>. Used by set_option when providing
     * string values for options.
     *
     * @tparam T Target type to parse into.
     * @param s Input string to parse.
     * @param v Reference to the variable to assign.
     * @throws std::invalid_argument if the whole string is not a valid value of type T.
     */
    template <typename T> static void from_string(const std::string &s, T &v) {
        reject_negative<T>(s);
        std::istringstream iss(s);
        if (!(iss >> v) || !(iss >> std::ws).eof())
            throw std::invalid_argument("Invalid value: " + s);
    }

    /** @brief Assign the whole string, including spaces. An empty string has no effect. */
    static void from_string(const std::string &s, std::string &v) {
        if (!s.empty())
            v = s;
    }

    /** @brief Parse a boolean value: true, false, 1 or 0. */
    static void from_string(const std::string &s, bool &v) {
        if (s == "true" || s == "1")
            v = true;
        else if (s == "false" || s == "0")
            v = false;
        else
            throw std::invalid_argument("Invalid boolean value: " + s);
    }

    /**
     * @brief Parse a comma-separated list of values into a vector.
     *
     * Tokens are split on the ',' character and each token is parsed using
     * operator>> into the vector element type T.
     *
     * @tparam T Element type of the vector.
     * @param s Comma-separated input string.
     * @param v Vector to populate (cleared before use).
     */
    template <typename T> static void from_string(const std::string &s, std::vector<T> &v) {
        v.clear();

        const size_t first = s.find_first_not_of(" \t\n\r");
        if (first == std::string::npos)
            return;
        const size_t last = s.find_last_not_of(" \t\n\r");
        const std::string value = s.substr(first, last - first + 1);

        // Accept JSON array syntax (e.g. [], [1,2,3]) from config files.
        if (!value.empty() && value.front() == '[') {
            const auto j = nlohmann::json::parse(value, nullptr, false);
            if (j.is_discarded() || !j.is_array())
                throw std::invalid_argument("Invalid vector value: " + s);
            for (const auto &item : j) {
                reject_negative<T>(item.dump());
                v.push_back(item.get<T>());
            }
            return;
        }

        std::istringstream iss(value);
        std::string token;

        while (std::getline(iss, token, ',')) {
            const size_t token_first = token.find_first_not_of(" \t\n\r");
            if (token_first == std::string::npos)
                continue;
            const size_t token_last = token.find_last_not_of(" \t\n\r");
            const std::string cleaned = token.substr(token_first, token_last - token_first + 1);
            reject_negative<T>(cleaned);
            std::istringstream tokenStream(token);
            T parsed{};
            tokenStream.str(cleaned);
            tokenStream.clear();
            if (!(tokenStream >> parsed))
                throw std::invalid_argument("Invalid vector value: " + s);
            v.push_back(parsed);
        }
    }
};
} // namespace ssce::core

#endif // SSCE_CORE_INTERFACE_H
