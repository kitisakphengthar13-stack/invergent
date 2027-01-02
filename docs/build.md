# Building Invergent

## Requirements

- C++20-compatible compiler
- CMake 3.28 or later
- Ninja
- vcpkg
- Git

The current development environment is Windows with MSVC.

## Dependencies

Native dependencies are managed through vcpkg manifest mode. CUDA Toolkit
and cuDSS are installed separately for CUDA development. Python binding
and test dependencies are installed with pip in the Python environment.

| Dependency | Purpose |
| --- | --- |
| Eigen | Numerical linear algebra. |
| Ceres Solver (2.3) | Nonlinear least-squares optimization. |
| NLopt | Complementary CPU optimization methods and nonlinear constraints. |
| CUDA Toolkit | Optional GPU acceleration. |
| cuDSS (1.0.0) | Optional CUDA sparse direct linear solving. |
| pybind11 | Python binding build dependency. |
| NumPy | Python runtime dependency. |
| pytest | Python testing. |
| SciPy | Numerical reference and sparse matrix tests. |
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

CUDA, test, and benchmark options activate their corresponding vcpkg
manifest features. Python bindings use the selected Python installation
and pybind11 from its environment.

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
| `invergent_python` | Python extension module, imported as `invergent`. |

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

`INVERGENT_BUILD_PYTHON` builds the Python extension using the selected
Python interpreter, its development headers and libraries, and pybind11.
Use a full x64 Python installation for the x64 Windows presets. The
Python interpreter used for development and testing must match the
extension ABI.

Create a virtual environment if one does not already exist. Install
pybind11 and NumPy in that environment, along with pytest and SciPy when
running tests. The source-build validation used Python 3.14.10. Do not install pybind11 through vcpkg for this build; the
vcpkg Python port can select a different interpreter and development
libraries.

```powershell
python -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $python -m pip install pybind11 numpy
& $python -m pip install pytest scipy
$pybind11 = & $python -m pybind11 --cmakedir
```

### CPU Release

```powershell
cmake --preset x64-release -B out/build/x64-python-cpu-release -DINVERGENT_ENABLE_CUDA=OFF -DINVERGENT_BUILD_PYTHON=ON -DINVERGENT_BUILD_TESTS=ON "-DPython_EXECUTABLE=$python" "-Dpybind11_DIR=$pybind11"
cmake --build out/build/x64-python-cpu-release
```

### CUDA Release

Set the CUDA and cuDSS development environment as described in [CUDA
Build](#cuda-build).

```powershell
cmake --preset x64-release -B out/build/x64-python-cuda-release -DINVERGENT_ENABLE_CUDA=ON -DINVERGENT_BUILD_PYTHON=ON -DINVERGENT_BUILD_TESTS=ON "-DPython_EXECUTABLE=$python" "-Dpybind11_DIR=$pybind11"
cmake --build out/build/x64-python-cuda-release
```

For Debug builds, use the `x64-debug` preset and separate build directories
ending in `-debug`.

### Python and Native Tests

CTest registers the Python suite when both `INVERGENT_BUILD_PYTHON` and
`INVERGENT_BUILD_TESTS` are enabled. It sets `PYTHONPATH` to the built
extension directory and selects the expected backend for pytest.

For CPU Release, set the native runtime directory and run CTest:

```powershell
$native = (Resolve-Path .\out\build\x64-python-cpu-release\vcpkg_installed\x64-windows\bin).Path
$originalPath = $env:PATH
$env:INVERGENT_TEST_DLL_DIRS = $native
$env:PATH = "$native;$originalPath"
ctest --test-dir out/build/x64-python-cpu-release --output-on-failure
$env:PATH = $originalPath
```

For CUDA Release, include the CUDA and cuDSS runtime directories. Set
`$cudssBin` to the installed cuDSS DLL directory before running the tests.

```powershell
$native = (Resolve-Path .\out\build\x64-python-cuda-release\vcpkg_installed\x64-windows\bin).Path
$originalPath = $env:PATH
$cudaBin = "$env:CUDA_PATH\bin\x64"
$cudssBin = "<cuDSS DLL directory>"
$env:INVERGENT_TEST_DLL_DIRS = "$native;$cudaBin;$cudssBin"
$env:PATH = "$env:INVERGENT_TEST_DLL_DIRS;$originalPath"
ctest --test-dir out/build/x64-python-cuda-release --output-on-failure
$env:PATH = $originalPath
```

Use the corresponding build directory and `debug/bin` instead of `bin`
for Debug configurations. If the vcpkg install location is overridden,
use the configured `VCPKG_INSTALLED_DIR` instead. The Python tests use
`INVERGENT_TEST_DLL_DIRS` with `os.add_dll_directory` on Windows; these
settings are for development builds, not the planned installed package.

The extension is available in the build directory. Wheel generation and
native CMake installation rules are pending.

## Distribution Strategy (Planned)

Binary distribution is planned following source-build validation of the
Python bindings.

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