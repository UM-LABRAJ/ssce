/**
 * @file        data_dir.hpp
 * @brief       Location of the data files of the CEC problems.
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

#ifndef SSCE_RPSOBC_PROBLEM_DATA_DIR_H
#define SSCE_RPSOBC_PROBLEM_DATA_DIR_H

#include <cstdlib>
#include <string>

#ifndef DATA_DIR
#define DATA_DIR "."
#endif

namespace ssce::rpsobc::problem {
/**
 * @brief Get the default directory of the data files.
 * @return Directory "rpsobc" within the environment variable SSCE_DATA_DIR if it is set and
 * not empty, otherwise within the installation directory defined at compile time.
 */
inline std::string default_data_dir() {
    const char *env = std::getenv("SSCE_DATA_DIR");
    return std::string(env != nullptr && *env != '\0' ? env : DATA_DIR) + "/rpsobc/";
}
} // namespace ssce::rpsobc::problem

#endif // SSCE_RPSOBC_PROBLEM_DATA_DIR_H
