/**
 * @file        data_file.hpp
 * @brief       Reader of the data files of the CEC problems.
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

#ifndef SSCE_RPSOBC_PROBLEM_DATA_FILE_H
#define SSCE_RPSOBC_PROBLEM_DATA_FILE_H

#include <cstddef>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ssce::rpsobc::problem {
/**
 * @brief Reader of numeric values separated by white space or commas. Every method throws
 * std::runtime_error with the file name if the file does not contain the expected values.
 */
class data_file {
  public:
    /** @brief Open the file. */
    explicit data_file(std::string file_name) : name(std::move(file_name)), file(name) {
        if (!file.is_open())
            throw std::runtime_error("Cannot open input file: " + name);
    }

    /** @brief Fill all elements of the vector with the next values. */
    template <typename T> void read(std::vector<T> &values) { read(file, values); }

    /** @brief Fill all elements of the matrix, row by row, with the next values. */
    template <typename T> void read(std::vector<std::vector<T>> &matrix) {
        for (auto &row : matrix)
            read(file, row);
    }

    /**
     * @brief Fill all elements of the vector with the first values of the next non-empty line. The
     * rest of the line is ignored.
     */
    template <typename T> void read_line(std::vector<T> &values) {
        std::string line;
        while (std::getline(file, line)) {
            if (line.find_first_not_of(" \t\r,") == std::string::npos)
                continue;
            std::istringstream stream(line);
            read(stream, values);
            return;
        }
        fail("missing line");
    }

    /** @brief Fill the vector with a permutation of the numbers 1, 2, ..., values.size(). */
    template <typename T> void read_permutation(std::vector<T> &values) {
        read(file, values);
        std::vector<bool> used(values.size(), false);
        for (const T value : values) {
            if (value < 1 || static_cast<size_t>(value) > values.size() || used[value - 1])
                fail("invalid permutation");
            used[value - 1] = true;
        }
    }

    /** @brief Check that the file does not contain any further values. */
    void expect_end() {
        skip_separators(file);
        if (file.peek() != std::istream::traits_type::eof())
            fail("too many values");
    }

    /** @brief Throw an exception that describes the problem with the file. */
    [[noreturn]] void fail(const std::string &reason) const {
        throw std::runtime_error("Invalid input file: " + name + " (" + reason + ")");
    }

  private:
    std::string name;   ///< Name of the file, used in error messages.
    std::ifstream file; ///< Input stream.

    static void skip_separators(std::istream &stream) {
        while ((stream >> std::ws) && stream.peek() == ',')
            stream.get();
    }

    template <typename T> void read(std::istream &stream, std::vector<T> &values) const {
        for (size_t i = 0; i < values.size(); i++) {
            skip_separators(stream);
            if (!(stream >> values[i]))
                fail("expected " + std::to_string(values.size()) + " values, value " +
                     std::to_string(i + 1) + " is missing or invalid");
        }
    }
};
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_DATA_FILE_H
