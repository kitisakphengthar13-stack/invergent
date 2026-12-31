# Building Invergent

## Requirements

- C++20-compatible compiler
- CMake 3.28 or later
- Ninja
- vcpkg
- Git

The current development environment is Windows with MSVC.

## Dependencies

Dependencies are managed through vcpkg manifest mode.

| Dependency | Purpose |
| --- | --- |
| Eigen | Numerical linear algebra. |
| Ceres Solver (2.3) | Nonlinear least-squares optimization. |
| NLopt | Complementary CPU optimization methods and nonlinear constraints. |
| CUDA Toolkit | Optional GPU acceleration. |
| cuDSS (1.0.0) | Optional CUDA sparse direct linear solving. |
| pybind11 | Python bindings. |
| GoogleTest | C++ testing. |
| Google Benchmark | Performance evaluation. |

The Ceres overlay port in `ports/ceres/` provides the required
Ceres configuration, including optional CUDA and cuDSS support.
CMake requires Ceres 2.3 and, for CUDA builds, cuDSS 1.0.0. The overlay
pins the Ceres source revision. See [Third-Party Notices](../THIRD_PARTY_NOTICES.md)
for dependency licenses.

## Build Options

All optional components are disabled by default.

| CMake option | Default |
| --- | --- |
| `INVERGENT_ENABLE_CUDA` | OFF |
| `INVERGENT_BUILD_PYTHON` | OFF |
| `INVERGENT_BUILD_TESTS` | OFF |
| `INVERGENT_BUILD_BENCHMARKS` | OFF |

Enabled options activate their corresponding vcpkg manifest features.

## Environment Setup

Run the following commands from an x64 Visual Studio Developer
PowerShell session at the repository root.

Set `VCPKG_ROOT` to the local vcpkg installation.

```powershell
$env:VCPKG_ROOT = "C:/vcpkg"
```

## CPU Build

### Debug

```powershell
cmake --preset x64-debug -DINVERGENT_ENABLE_CUDA=OFF -DINVERGENT_BUILD_TESTS=ON
cmake --build out/build/x64-debug
```

### Release

```powershell
cmake --preset x64-release -DINVERGENT_ENABLE_CUDA=OFF -DINVERGENT_BUILD_TESTS=ON
cmake --build out/build/x64-release
```

## CUDA Build

Install a compatible NVIDIA CUDA Toolkit and cuDSS package.

Set `cudss_DIR` to the directory containing the cuDSS CMake package
configuration. The variable must also be available within the vcpkg
port build environment.

```powershell
$env:cudss_DIR = "<cuDSS CMake package directory>"
$env:VCPKG_KEEP_ENV_VARS = "cudss_DIR"
```

Configure CUDA in a separate build directory.

```powershell
cmake --preset x64-debug -B out/build/x64-cuda-debug -DINVERGENT_ENABLE_CUDA=ON -DINVERGENT_BUILD_TESTS=ON
cmake --build out/build/x64-cuda-debug
```

The CUDA and cuDSS runtime libraries must be discoverable when
executing CUDA-enabled binaries. Local configure and test presets may
provide the required PATH. Running an executable directly requires the
same runtime directories in the current environment.

## CMake Targets

| Target | Description |
| --- | --- |
| `invergent_benchmarks` | Native CPU and CUDA performance benchmarks. |
| `invergent` | Static C++ library. |
| `Invergent::invergent` | Public CMake alias. |
| `dependency_tests` | External dependency verification. |
| `invergent_tests` | Invergent core verification. |

The `invergent` target links `Ceres::ceres` and `NLopt::nlopt` publicly. Both are required in CPU and CUDA builds because the public C++ API exposes their types or templates. NLopt itself runs on the CPU. `Eigen3::Eigen` is linked privately for the post-solve analysis implementation.

The library can be consumed as a CMake subproject when the parent
project provides the required dependencies. With vcpkg manifest mode,
the parent project must arrange the dependencies and requested features
before its first `project()` call.

```cmake
add_subdirectory(invergent)

target_link_libraries(application PRIVATE
    Invergent::invergent
)
```

## Running Tests

```powershell
ctest --test-dir out/build/x64-debug --output-on-failure
ctest --test-dir out/build/x64-release --output-on-failure
```

For CUDA-enabled builds:

```powershell
ctest --test-dir out/build/x64-cuda-debug --output-on-failure
```

See [testing.md](testing.md) for validation requirements.

## Python Bindings

`INVERGENT_BUILD_PYTHON` currently configures the Python and pybind11
dependencies.

The Python extension, installation rules, and wheel generation are not
implemented. A native CMake installation package is also pending.

## Distribution Strategy (Planned)

Binary distribution is planned after the Python bindings are implemented
and tested.

- Build separate CPU-only and CUDA-enabled Python wheels. Installing
  CUDA runtime packages does not enable CUDA in a CPU-only binary.
- Bundle Ceres, NLopt, and their required redistributable native
  dependencies. Preserve the pinned Ceres revision and inspect the
  final binaries for dynamic and statically linked dependencies.
- Eigen and pybind11 are compiled through their header interfaces and
  do not require separate end-user installation.
- Declare NumPy as a Python runtime dependency. For the CUDA wheel,
  prefer version-compatible official NVIDIA Python packages for
  required runtime libraries rather than duplicating their binaries
  in the Invergent wheel.
- Determine the exact NVIDIA package set and compatible versions from
  the final CUDA binary and libraries, including dependencies loaded
  at runtime. Candidate packages include:
  [CUDA Runtime](https://pypi.org/project/nvidia-cuda-runtime/),
  [cuBLAS](https://pypi.org/project/nvidia-cublas/),
  [cuSOLVER](https://pypi.org/project/nvidia-cusolver/),
  [cuSPARSE](https://pypi.org/project/nvidia-cusparse/),
  [cuDSS for CUDA 13](https://pypi.org/project/nvidia-cudss-cu13/),
  [NVRTC](https://pypi.org/project/nvidia-cuda-nvrtc/), and
  [nvJitLink](https://pypi.org/project/nvidia-nvjitlink/).
  This is not a finalized dependency manifest.
- Configure runtime library discovery within the installed package
  without requiring users to edit their system PATH.
- Exclude development-only tools, test and benchmark binaries, debug
  libraries, and the full CUDA Toolkit from Python runtime packages.
  A compatible NVIDIA driver remains a system requirement for CUDA
  execution; required MSVC runtime components must be accounted for.
- Verify third-party licenses against the resolved dependency versions
  and linkage. Include required notices, license texts, and source or
  relinking materials where applicable. Review the LGPL components in
  the dependency chain and the NVIDIA redistribution conditions listed
  in [Third-Party Notices](../THIRD_PARTY_NOTICES.md).

Validate the installed CPU and CUDA wheels in isolated environments
without a native development toolchain or separately installed CUDA
Toolkit or cuDSS. Verify dependency installation, import, numerical
correctness, and CUDA operation with a compatible driver.

Generated binaries and third-party runtime libraries belong in release
artifacts, not the source repository.

## Benchmarks

Enable `INVERGENT_BUILD_BENCHMARKS` to build the benchmark executable.

For CPU Release:

```powershell
cmake --preset x64-release -DINVERGENT_ENABLE_CUDA=OFF -DINVERGENT_BUILD_BENCHMARKS=ON
cmake --build out/build/x64-release
```

For CUDA Release:

```powershell
cmake --preset x64-release -B out/build/x64-cuda-release -DINVERGENT_ENABLE_CUDA=ON -DINVERGENT_BUILD_BENCHMARKS=ON
cmake --build out/build/x64-cuda-release
```

Run the benchmark executable with:

```powershell
.\out\build\x64-release\invergent_benchmarks.exe --benchmark_repetitions=5
```

CUDA-enabled builds include both CPU and CUDA benchmarks. CUDA and cuDSS runtime libraries must be discoverable when running the executable.

Performance measurements should use Release builds.

## Build Configuration

Shared configurations are maintained in `CMakePresets.json`.
Machine-specific settings belong in `CMakeUserPresets.json`.

CPU and CUDA configurations must use separate build directories.

The Ceres source revision is pinned by its overlay port.
Full dependency reproducibility requires pinning the vcpkg registry
revision and recording external toolkit versions.