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
The listed versions are the versions requested by CMake; the overlay
pins a specific Ceres development revision.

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
executing CUDA-enabled binaries.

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

The Python extension target, package configuration, installation
rules, and wheel generation are pending implementation.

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