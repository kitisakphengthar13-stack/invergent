vcpkg_from_git(
    OUT_SOURCE_PATH SOURCE_PATH
    URL https://ceres-solver.googlesource.com/ceres-solver
    REF c32e2b0f0fbb9e0b6b523b7e6282a6ea32544f08
)

set(FEATURE_OPTIONS
    -DWITH_CUDA=OFF
    -DWITH_CUDSS=OFF
)

if("cuda" IN_LIST FEATURES)
    vcpkg_find_cuda(OUT_CUDA_TOOLKIT_ROOT cuda_toolkit_root)

    set(FEATURE_OPTIONS
        -DWITH_CUDA=default
        -DWITH_CUDSS=ON
        "-DCMAKE_CUDA_COMPILER=${NVCC}"
        "-DCUDAToolkit_ROOT=${cuda_toolkit_root}"
        "-Dcudss_DIR=$ENV{cudss_DIR}"
    )
endif()

vcpkg_cmake_configure(
    SOURCE_PATH "${SOURCE_PATH}"
    OPTIONS
        ${FEATURE_OPTIONS}
        -DWITH_EIGENSPARSE=ON
        -DWITH_EIGENMETIS=ON
        -DWITH_SCHUR_SPECIALIZATIONS=ON
        -DWITH_SUITESPARSE=OFF
        -DWITH_LAPACK=OFF
        -DWITH_MKL=OFF
        -DWITH_UNINSTALL_TARGET=OFF
        -DBUILD_TESTING=OFF
        -DBUILD_EXAMPLES=OFF
        -DBUILD_BENCHMARKS=OFF
        -DBUILD_DOCUMENTATION=OFF
)

vcpkg_cmake_install()
vcpkg_copy_pdbs()
vcpkg_cmake_config_fixup(CONFIG_PATH "lib/cmake/Ceres")

file(REMOVE_RECURSE
    "${CURRENT_PACKAGES_DIR}/debug/include"
    "${CURRENT_PACKAGES_DIR}/debug/share"
)

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE")