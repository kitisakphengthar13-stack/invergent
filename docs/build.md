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
settings are for development builds, not installed wheels.

The extension is available in the build directory. Release wheels are
built separately from the development test configurations.

## Binary Distribution

### Native CMake Installation

Release packages are available from the [GitHub release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0).
Extract the corresponding CPU or CUDA archive before configuring the
consuming project.

The installed C++ package contains the static Invergent library, public
headers, CMake package configuration, and license files. It does not
bundle the external native dependencies. Consumers must provide
compatible Eigen, Ceres and NLopt CMake packages; CUDA installations
also require CUDA Toolkit and a CUDA/cuDSS-enabled Ceres build.

Install from the selected configured build directory:

```powershell
cmake --install out/build/x64-cpu-release --prefix out/install/x64-cpu-release
```

A consuming project can use:

```cmake
find_package(Invergent CONFIG REQUIRED)
target_link_libraries(application PRIVATE Invergent::invergent)
```

Set CMAKE_PREFIX_PATH to the installed package and make the external
dependencies discoverable. Use the matching Debug or Release
configuration and CPU or CUDA dependency set.

### Python Wheel Installation

The tested artifacts are Windows x64 CPython 3.14 wheels, version 0.1.0.

| Distribution | Import | Runtime |
| --- | --- | --- |
| invergent | invergent | CPU |
| invergent-cu13 | invergent | CPU and CUDA |

Install one wheel only. Both distributions provide the same import
package; importing with both installed raises ImportError. To switch
variants, uninstall both and install the desired wheel.

Install the CPU distribution from PyPI:

```powershell
pip install invergent
```

Or install the CUDA distribution:

```powershell
pip install invergent-cu13
```

For local development, install a locally built wheel from the repository
root in the desired Python environment:

```powershell
python -m pip install (Get-ChildItem dist/cpu -Filter *.whl).FullName
```

For CUDA, use dist/cuda instead. Both wheels declare NumPy and bundle
Ceres, NLopt, Abseil, METIS (with statically linked GKlib), and the
unmodified redistributable msvcp140.dll. Eigen and pybind11 are compiled
through their header interfaces. The CUDA wheel declares these
additional direct dependencies:

- nvidia-cublas==13.10.0.20
- nvidia-cusolver==12.4.1.2
- nvidia-cusparse==12.9.4.2
- nvidia-cuda-nvrtc==13.5.37
- nvidia-cudss-cu13==1.0.0.35

Transitive dependencies are resolved by pip. NVIDIA DLLs are excluded
from the wheel and discovered from the installed NVIDIA packages.
CUDA requires a compatible NVIDIA driver; the full toolkit and cuDSS
SDK are development requirements, not wheel installation requirements.

### Release Artifacts

The CPU build uses pyproject.toml; the CUDA build uses the contents of
pyproject.cuda.toml as pyproject.toml during wheel generation. The
CUDA build uses the corresponding CUDA-enabled native dependencies.
Restore the CPU configuration after generating the CUDA wheel.

Repair the raw wheels with delvewheel, using the corresponding native
dependency bin directory and the MSVC Redistributable directory.
Exclude the NVIDIA DLLs from the CUDA wheel and use the package's
custom patch location. Do not modify msvcp140.dll. The resulting
wheels are stored in dist/cpu and dist/cuda.

Include the applicable notices, license texts and corresponding
source materials with the public release; see
[Third-Party Notices](../THIRD_PARTY_NOTICES.md). Generated binaries and
source archives belong in release artifacts, not Git.

The installed wheels were validated locally in separate Python
environments with a restricted process PATH. A separate Windows
installation without the development tools has not been tested.
Version 0.1.0 is published on [GitHub](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0),
[PyPI (CPU)](https://pypi.org/project/invergent/0.1.0/) and
[PyPI (CUDA)](https://pypi.org/project/invergent-cu13/0.1.0/).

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

The Ceres source revision is pinned by its overlay port. The vcpkg
manifest pins registry baseline 97085b00efdb109e522b6a19ee6261358b3a7b31.
External toolkit versions must match the selected build configuration.