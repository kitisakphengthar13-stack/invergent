cmake_minimum_required(VERSION 3.28)

option(INVERGENT_ENABLE_CUDA "Enable CUDA acceleration" OFF)
option(INVERGENT_BUILD_PYTHON "Build Python bindings" OFF)
option(INVERGENT_BUILD_TESTS "Build tests" OFF)
option(INVERGENT_BUILD_BENCHMARKS "Build benchmarks" OFF)

if(INVERGENT_ENABLE_CUDA)
    list(APPEND VCPKG_MANIFEST_FEATURES "cuda")
endif()

if(INVERGENT_BUILD_TESTS)
    list(APPEND VCPKG_MANIFEST_FEATURES "tests")
endif()

if(INVERGENT_BUILD_BENCHMARKS)
    list(APPEND VCPKG_MANIFEST_FEATURES "benchmarks")
endif()

project(Invergent VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 CONFIG REQUIRED)
find_package(NLopt CONFIG REQUIRED)

if(INVERGENT_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(cudss 1.0.0 CONFIG REQUIRED)
    find_package(Ceres 2.3 CONFIG REQUIRED COMPONENTS CUDA cuDSS)
else()
    find_package(Ceres 2.3 CONFIG REQUIRED)
endif()

# Core C++ library
add_library(invergent STATIC
    src/problem.cpp
    src/solver.cpp
    src/analysis.cpp
)

add_library(Invergent::invergent ALIAS invergent)

target_include_directories(invergent PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_features(invergent PUBLIC cxx_std_20)

target_link_libraries(invergent
    PUBLIC
        Ceres::ceres
        NLopt::nlopt
    PRIVATE
        Eigen3::Eigen
)

if(INVERGENT_ENABLE_CUDA)
    target_compile_definitions(invergent PRIVATE
        INVERGENT_ENABLE_CUDA
    )

    target_link_libraries(invergent PRIVATE
        CUDA::cudart
    )
endif()

# Python bindings
if(INVERGENT_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)

    set_target_properties(invergent PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )

    pybind11_add_module(invergent_python MODULE
        src/python/bindings.cpp
    )

    target_link_libraries(invergent_python PRIVATE
        Invergent::invergent
    )

    set_target_properties(invergent_python PROPERTIES
        OUTPUT_NAME invergent
        ARCHIVE_OUTPUT_NAME invergent_python
    )

    install(
        TARGETS invergent_python
        LIBRARY DESTINATION invergent
        COMPONENT Python
    )
endif()

# Tests
if(INVERGENT_BUILD_TESTS)
    find_package(GTest CONFIG REQUIRED)

    enable_testing()
    include(GoogleTest)

    # External dependency verification
    add_executable(dependency_tests
        tests/cpp/dependencies.cpp
    )

    target_link_libraries(dependency_tests PRIVATE
        GTest::gtest_main
        Eigen3::Eigen
        Ceres::ceres
        NLopt::nlopt
    )

    if(INVERGENT_ENABLE_CUDA)
        target_compile_definitions(dependency_tests PRIVATE
            INVERGENT_ENABLE_CUDA
        )
    endif()

    gtest_discover_tests(dependency_tests DISCOVERY_MODE PRE_TEST)

    # Invergent core verification
    add_executable(invergent_tests
        tests/cpp/inversion.cpp
        tests/cpp/analysis.cpp
    )

    target_link_libraries(invergent_tests PRIVATE
        GTest::gtest_main
        Invergent::invergent
    )

    if(INVERGENT_ENABLE_CUDA)
        target_compile_definitions(invergent_tests PRIVATE
            INVERGENT_ENABLE_CUDA
        )
    endif()

    gtest_discover_tests(invergent_tests
        DISCOVERY_MODE PRE_TEST
        TEST_FILTER "-Inversion.CudaBackendUnavailable"
    )

    # Run the unavailable-backend test with no visible CUDA devices.
    gtest_discover_tests(invergent_tests
        DISCOVERY_MODE PRE_TEST
        TEST_FILTER "Inversion.CudaBackendUnavailable"
        PROPERTIES
            ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1"
    )

    # Python bindings verification
    if(INVERGENT_BUILD_PYTHON)
        if(INVERGENT_ENABLE_CUDA)
            set(python_test_backend "cuda")
        else()
            set(python_test_backend "cpu")
        endif()

        add_test(
            NAME invergent_python_tests
            COMMAND
                "${Python_EXECUTABLE}" -m pytest
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/python"
                -v
        )

        set_tests_properties(invergent_python_tests PROPERTIES
            ENVIRONMENT
                "PYTHONPATH=$<TARGET_FILE_DIR:invergent_python>;INVERGENT_TEST_BACKEND=${python_test_backend}"
        )
    endif()
endif()

# Benchmarks
if(INVERGENT_BUILD_BENCHMARKS)
    find_package(benchmark CONFIG REQUIRED)

    add_executable(invergent_benchmarks
        benchmarks/inversion.cpp
    )

    target_link_libraries(invergent_benchmarks PRIVATE
        benchmark::benchmark
        Invergent::invergent
    )

    if(INVERGENT_ENABLE_CUDA)
        target_compile_definitions(invergent_benchmarks PRIVATE
            INVERGENT_ENABLE_CUDA
        )
    endif()
endif()

# Native installation
install(
    TARGETS invergent
    EXPORT InvergentTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    COMPONENT Development
)

install(
    DIRECTORY include/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    COMPONENT Development
)

install(
    EXPORT InvergentTargets
    FILE InvergentTargets.cmake
    NAMESPACE Invergent::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Invergent
    COMPONENT Development
)

configure_package_config_file(
    cmake/InvergentConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/InvergentConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Invergent
)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/InvergentConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY ExactVersion
)

install(
    FILES
        ${CMAKE_CURRENT_BINARY_DIR}/InvergentConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/InvergentConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Invergent
    COMPONENT Development
)

install(
    FILES
        LICENSE
        THIRD_PARTY_NOTICES.md
    DESTINATION ${CMAKE_INSTALL_DATADIR}/invergent
    COMPONENT Development
)

install(
    DIRECTORY licenses/
    DESTINATION ${CMAKE_INSTALL_DATADIR}/invergent/licenses
    COMPONENT Development
)