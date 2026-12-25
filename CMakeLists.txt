cmake_minimum_required(VERSION 3.18...4.0)
project(ssce VERSION 1.0.0 LANGUAGES CXX)

# Install into the build directory unless CMAKE_INSTALL_PREFIX is given explicitly.
# Must be set before GNUInstallDirs, which derives CMAKE_INSTALL_FULL_* from it.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}" CACHE PATH "Installation prefix" FORCE)
endif()

include(CheckCXXCompilerFlag)
include(CheckLanguage)
include(GNUInstallDirs)
include(CTest)

function(check_and_update_submodule dir url)
    file(RELATIVE_PATH rel_dir "${CMAKE_SOURCE_DIR}" "${dir}")
    if(NOT EXISTS "${dir}/.git")
        message(STATUS "Submodule not found in ${dir}. Attempting to initialize...")
        if(GIT_FOUND)
            execute_process(
                COMMAND ${GIT_EXECUTABLE} submodule update --init --recursive ${rel_dir}
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                RESULT_VARIABLE result
                OUTPUT_VARIABLE out
                ERROR_VARIABLE err
            )
        else()
            set(result 1)
            set(err "Git executable not found")
        endif()

        if(NOT result EQUAL 0)
            if(GIT_FOUND)
                execute_process(
                    COMMAND ${GIT_EXECUTABLE} clone ${url} ${dir}
                    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                    RESULT_VARIABLE clone_result
                    OUTPUT_VARIABLE clone_out
                    ERROR_VARIABLE clone_err
                )
            else()
                set(clone_result 1)
                set(clone_err "Git executable not found")
            endif()

            if(NOT clone_result EQUAL 0)
                message(FATAL_ERROR
                    "Failed to initialize dependency ${dir}.\n"
                    "Submodule error:\n${err}\n"
                    "Clone error:\n${clone_err}")
            endif()
        endif()

        include_directories(SYSTEM ${dir}/include/)
        message(STATUS "Dependency ${dir} initialized successfully.")
    else()
        include_directories(SYSTEM ${dir}/include/)
        message(STATUS "Submodule ${dir} already exists.")
    endif()
endfunction()

option(BUILD_DOC "Build documentation" OFF)
option(USE_MPI "Build with MPI support" ON)
option(USE_CUDA "Build with CUDA support" OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -DNDEBUG")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}	-Wall -W -pedantic -march=native")
add_compile_definitions(COMPILER="${CMAKE_CXX_COMPILER_ID}_${CMAKE_CXX_COMPILER_VERSION}")

find_package(Threads REQUIRED)
find_package(ZLIB REQUIRED)
find_package(Git)

if(BUILD_DOC)
    find_package(Doxygen QUIET)
endif()

if(USE_MPI)
    find_package(MPI QUIET)
endif()

if(USE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
endif ()

set(EXTERNAL_DIR "${CMAKE_SOURCE_DIR}/external")
set(CXXOPTS_DIR "${EXTERNAL_DIR}/cxxopts")
set(JSON_DIR "${EXTERNAL_DIR}/json")

check_and_update_submodule(${CXXOPTS_DIR} https://github.com/jarro2783/cxxopts.git)
check_and_update_submodule(${JSON_DIR} https://github.com/nlohmann/json.git)

file(GLOB CORE ${CORE} src/ssce/core/*.cpp)
file(GLOB CORE ${CORE} src/ssce/core/rpsobc/*.cpp)
file(GLOB CORE ${CORE} src/ssce/core/rpsobc/evaluator/*.cpp)
file(GLOB RPSOBC ${RPSOBC} src/ssce/rpsobc/algorithm/*.cpp)
file(GLOB RPSOBC ${RPSOBC} src/ssce/rpsobc/problem/*.cpp)
file(GLOB RPSOBC ${RPSOBC} src/ssce/rpsobc/problem/*.cu)

if(GIT_FOUND)
    execute_process(
            COMMAND ${GIT_EXECUTABLE} describe --tags --dirty --always
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
            RESULT_VARIABLE GIT_RESULT
            OUTPUT_VARIABLE GIT_DESCRIBE
            OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endif()

# Default version from project(); a git tag vX.Y.Z overrides it.
set(VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
set(VERSION_MINOR ${PROJECT_VERSION_MINOR})
set(VERSION_PATCH ${PROJECT_VERSION_PATCH})

if(GIT_DESCRIBE MATCHES
        "^v([0-9]+)\\.([0-9]+)\\.([0-9]+)(-.+)?$")
    set(VERSION_MAJOR "${CMAKE_MATCH_1}")
    set(VERSION_MINOR "${CMAKE_MATCH_2}")
    set(VERSION_PATCH "${CMAKE_MATCH_3}")
    set(GIT_SUFFIX "${CMAKE_MATCH_4}")
endif()
set(VERSION_STRING "${VERSION_MAJOR}.${VERSION_MINOR}.${VERSION_PATCH}")

configure_file(
        ${CMAKE_SOURCE_DIR}/src/ssce/core/version.h.in
        ${CMAKE_BINARY_DIR}/generated/ssce/version.h
        @ONLY
)

if(DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_LIST_DIR}/Doxyfile)
    set(DOXYGEN_OUT ${CMAKE_BINARY_DIR}/Doxyfile)
    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
    message(STATUS "Doxygen build started")
    add_custom_target(doc_doxygen ALL
        COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
        WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
        COMMENT "Generating API documentation with Doxygen"
        VERBATIM)
else()
    set(DOXYGEN_FOUND FALSE)
endif()

if(MPI_CXX_FOUND)
    add_definitions(-DUSE_MPI)
    include_directories(SYSTEM ${MPI_INCLUDE_PATH})
else()
    set(MPI_CXX_FOUND FALSE)
endif()

if(CUDAToolkit_FOUND)
    set(CMAKE_CUDA_ARCHITECTURES "native")
    set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)
    add_definitions(-DSSCE_CUDA_VERSION=\"${CMAKE_CUDA_COMPILER_VERSION}\")
    include_directories(SYSTEM ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    find_library(CUDART_LIBRARY cudart ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true --expt-relaxed-constexpr")
else()
    set(CUDAToolkit_FOUND FALSE)
endif()

add_library(core ${CORE})
set_target_properties(core PROPERTIES VERSION ${VERSION_STRING})
target_include_directories(core PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src>
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(core ${MPI_LIBRARIES} ${CUDART_LIBRARY} Threads::Threads ZLIB::ZLIB)

add_library(rpsobc ${RPSOBC})
target_include_directories(rpsobc PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_definitions(rpsobc PUBLIC DATA_DIR="${CMAKE_INSTALL_FULL_DATADIR}/ssce")
target_link_libraries(rpsobc core)

add_executable(ssce src/ssce/main.cpp)
target_link_libraries(ssce rpsobc core)

install(TARGETS core rpsobc ssce
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT Runtime
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Runtime
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT Devel
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/src/ssce/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ssce
        FILES_MATCHING
        PATTERN "*.h" PATTERN "*.hpp"
)

install(FILES
        ${CMAKE_BINARY_DIR}/generated/ssce/version.h
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/ssce
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/data/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}
        COMPONENT Data
)

message(STATUS "==============================================")
message(STATUS "Scalable Stochastic Computing Environment")
message(STATUS "SSCE ${VERSION_STRING}")
message(STATUS "Type ${CMAKE_BUILD_TYPE}")
message(STATUS "Compiler ${CMAKE_CXX_COMPILER}")
message(STATUS "Git ${GIT_DESCRIBE}")
message(STATUS "Doxygen ${DOXYGEN_FOUND}")
message(STATUS "MPI ${MPI_CXX_FOUND}")
message(STATUS "CUDA ${CUDAToolkit_FOUND}")
message(STATUS "ZLIB version: ${ZLIB_VERSION_STRING}")
message(STATUS "==============================================")

file(COPY ${CMAKE_SOURCE_DIR}/data/ DESTINATION ${CMAKE_BINARY_DIR}/share/ssce)

add_test(NAME ssce_test COMMAND $<TARGET_FILE:ssce> -t)
set_tests_properties(ssce_test PROPERTIES FAIL_REGULAR_EXPRESSION "FAILED|failed|> Error:")
# Use the data copied to the build directory, so that the test also works before installation.
set_tests_properties(ssce_test PROPERTIES ENVIRONMENT "SSCE_DATA_DIR=${CMAKE_BINARY_DIR}/share/ssce")

# These runs have no limit, so they end only when the target is reached; otherwise, the test fails
# with a timeout.
set(TEST_RUN -a jDE -p Sphere -D 5 --bkt)
add_test(NAME ssce_alg_threads COMMAND $<TARGET_FILE:ssce> -r 2 ${TEST_RUN} --algThreads 2 -l test_threads)
set(RUN_TESTS ssce_alg_threads)

# The controller options select the algorithm and the problem; other sections must match them.
set(CONFIG_CONTROLLER "\"controller\": {\"options\": {\"alg\": \"DE\", \"prob\": \"Sphere\", \"runs\": 1, \"label\": \"test_config\"}}")
file(WRITE ${CMAKE_BINARY_DIR}/test_match.json
        "{${CONFIG_CONTROLLER}, \"algorithm\": {\"info\": {\"name\": \"DE\"}, \"options\": {\"nfesLmt\": 1000}}}")
file(WRITE ${CMAKE_BINARY_DIR}/test_mismatch.json
        "{${CONFIG_CONTROLLER}, \"algorithm\": {\"info\": {\"name\": \"jDE\"}, \"options\": {\"nfesLmt\": 1000}}}")
add_test(NAME ssce_config COMMAND $<TARGET_FILE:ssce> -c test_match.json)
add_test(NAME ssce_config_mismatch COMMAND $<TARGET_FILE:ssce> -c test_mismatch.json)
set_tests_properties(ssce_config_mismatch PROPERTIES TIMEOUT 60
        PASS_REGULAR_EXPRESSION "does not match the algorithm")
list(APPEND RUN_TESTS ssce_config)
if(MPI_CXX_FOUND AND MPIEXEC_EXECUTABLE)
    set(MPI_LAUNCH ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
    add_test(NAME ssce_mpi_run COMMAND ${MPI_LAUNCH} $<TARGET_FILE:ssce> ${MPIEXEC_POSTFLAGS}
            -r 4 ${TEST_RUN} --mpi run -l test_mpi_run)
    add_test(NAME ssce_mpi_alg COMMAND ${MPI_LAUNCH} $<TARGET_FILE:ssce> ${MPIEXEC_POSTFLAGS}
            -r 2 ${TEST_RUN} --mpi alg --mpiSync 0 -l test_mpi_alg)
    list(APPEND RUN_TESTS ssce_mpi_run ssce_mpi_alg)
    set_tests_properties(ssce_mpi_run ssce_mpi_alg PROPERTIES PROCESSORS 2)
endif()
set_tests_properties(${RUN_TESTS} PROPERTIES TIMEOUT 60 FAIL_REGULAR_EXPRESSION "failed,|> Error:")
