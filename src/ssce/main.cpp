/**
 * @file        main.cpp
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

#include "ssce/core/controller.hpp"
#include "ssce/rpsobc/algorithm/de.hpp"
#include "ssce/rpsobc/algorithm/de2.hpp"
#include "ssce/rpsobc/algorithm/jde.hpp"
#include "ssce/rpsobc/algorithm/jso.hpp"
#include "ssce/rpsobc/algorithm/jsowpsm.hpp"
#include "ssce/rpsobc/algorithm/lshade.hpp"
#include "ssce/rpsobc/algorithm/pso.hpp"
#include "ssce/rpsobc/problem/cec13lsgo.hpp"
#include "ssce/rpsobc/problem/cec17.hpp"
#include "ssce/rpsobc/problem/cec19.hpp"
#include "ssce/rpsobc/problem/ljc.hpp"
#include "ssce/rpsobc/problem/pfo.hpp"
#include "ssce/rpsobc/problem/rastrigin.hpp"
#include "ssce/rpsobc/problem/sphere.hpp"
#include "ssce/rpsobc/problem/weierstrass.hpp"
#include "ssce/rpsobc/problem/whitley.hpp"

/**
 * @brief Initializes the controller, registers problems and algorithms, sets up test cases, and
 * runs the controller.
 * @param argc Argument count of command-line arguments.
 * @param argv Argument vector of command-line arguments.
 * @return Exit code (0 for success, non-zero for errors).
 */
auto main(const int argc, char *argv[]) -> int {
    ssce::core::controller c(argc, argv);
    c.add_problem<ssce::rpsobc::problem::rastrigin>();
    c.add_problem<ssce::rpsobc::problem::sphere>();
    c.add_problem<ssce::rpsobc::problem::weierstrass>();
    c.add_problem<ssce::rpsobc::problem::whitley>();
    c.add_problem<ssce::rpsobc::problem::pfo>();
    c.add_problem<ssce::rpsobc::problem::ljc>();
    c.add_problem<ssce::rpsobc::problem::cec13lsgo>();
    c.add_problem<ssce::rpsobc::problem::cec19>();
    c.add_problem<ssce::rpsobc::problem::cec17>();
    c.add_algorithm<ssce::rpsobc::algorithm::de>();
    c.add_algorithm<ssce::rpsobc::algorithm::de2>();
    c.add_algorithm<ssce::rpsobc::algorithm::jde>();
    c.add_algorithm<ssce::rpsobc::algorithm::pso>();
    c.add_algorithm<ssce::rpsobc::algorithm::lshade>();
    c.add_algorithm<ssce::rpsobc::algorithm::jso>();
    c.add_algorithm<ssce::rpsobc::algorithm::jsowpsm>();

    const std::vector<std::shared_ptr<ssce::core::algorithm>> alg_list = c.get_algorithm_list();
    std::vector<std::shared_ptr<ssce::core::problem>> prob_list;
    prob_list.push_back(std::make_shared<ssce::rpsobc::problem::weierstrass>());
    prob_list.push_back(std::make_shared<ssce::rpsobc::problem::rastrigin>());
    prob_list.push_back(std::make_shared<ssce::rpsobc::problem::sphere>());

    for (const auto &registered : alg_list) {
        if (registered->get_type() == "rpsobc") {
            // The limits of the tests must not change the default values of registered algorithms.
            const std::unique_ptr<ssce::core::algorithm> a = registered->clone();
            a->set_bkt();
            a->set_nfes_lmt(1000000);
            a->set_runtime_lmt(1);
            for (auto &p : prob_list) {
                p->set_D(5);
                c.add_test(*p, *a,
                           a->get_name() + "_" + p->get_name() + "_D" + std::to_string(p->get_D()));
#ifdef SSCE_CUDA_VERSION
                for (auto mode = ssce::core::problem::gpu_mode_t::thread;
                     mode <= ssce::core::problem::gpu_mode_t::block;
                     mode =
                         static_cast<ssce::core::problem::gpu_mode_t>(static_cast<int>(mode) + 1)) {
                    p->set_evaluator("cuda");
                    p->set_gpu_mode(mode);
                    c.add_test(*p, *a,
                               a->get_name() + "_" + p->get_name() + "_D" +
                                   std::to_string(p->get_D()) + "_CUDA_" +
                                   ssce::core::problem::gpu_mode_to_string(mode));
                }
                p->set_evaluator("cpu");
#endif
            }
            // LJC sets its dimension during the initialization of the problem.
            ssce::rpsobc::problem::ljc ljc;
            ljc.set_N(5);
            c.add_test(ljc, *a, a->get_name() + "_" + ljc.get_name() + "_N5");
        }
    }
    return c.run();
}
