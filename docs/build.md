# Installation and Integration

## Supported Distributions

Version 0.1.0 provides the following tested binary distributions for Windows x64.

| Package | Requirements | Distribution |
| --- | --- | --- |
| Python CPU | CPython 3.14 x64 | [PyPI: invergent](https://pypi.org/project/invergent/0.1.0/) |
| Python CUDA | CPython 3.14 x64, compatible NVIDIA GPU and driver | [PyPI: invergent-cu13](https://pypi.org/project/invergent-cu13/0.1.0/) |
| C++ CPU | Compatible x64 MSVC Release toolchain and native dependencies | [GitHub Release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0) |
| C++ CUDA | Compatible x64 MSVC Release toolchain, native dependencies, CUDA Toolkit and cuDSS | [GitHub Release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0) |

Only Release C++ archives are published. The Python wheels are tagged `cp314-cp314-win_amd64`. Other platforms, Python versions, architectures and toolchains are not covered by these published binaries.

## Python Installation

Create or select an environment using CPython 3.14 x64. Install one distribution:

```powershell
python -m pip install invergent
```

For CUDA 13 instead:

```powershell
python -m pip install invergent-cu13
```

Both expose `import invergent`. Do not install both in the same environment. A CUDA-enabled package still supports CPU execution, which remains the default. To switch distributions, uninstall both before installing the desired variant:

```powershell
python -m pip uninstall invergent invergent-cu13
python -m pip install invergent-cu13
```

Check the installed package:

```python
import invergent as inv

status = inv.cuda_status()
print(status.build_enabled, status.device_count, status.error)
```

See [Python API](python-api.md) for solving problems and [CUDA acceleration](cuda.md) for selecting the GPU backend.

A wheel may also be downloaded from the [GitHub release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0) and installed with `python -m pip install <wheel-file>`. pip resolves the declared dependencies.

### Included and External Dependencies

| Component | Python wheel |
| --- | --- |
| Invergent, Ceres, NLopt, Abseil, METIS with GKlib | Included |
| Eigen and pybind11 | Compiled header code; no separate installation |
| MSVC C++ runtime | msvcp140.dll included; other required Windows/Python runtime DLLs must be available |
| NumPy | Installed by pip |
| NVIDIA runtime libraries | Installed by pip for invergent-cu13 only |
| NVIDIA driver | Installed separately for CUDA execution |
| CUDA Toolkit and cuDSS SDK | Not required to install the Python wheel |
| SciPy, matplotlib, pytest | Not required by Invergent |

The CUDA wheel declares NVIDIA cuBLAS, cuSOLVER, cuSPARSE, NVRTC and cuDSS packages. Their transitive dependencies are resolved by pip. NVIDIA DLLs are loaded from the installed NVIDIA packages rather than bundled in the Invergent wheel.

If the Windows C++ runtime is missing, install the [Microsoft Visual C++ Redistributable for x64](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Installing the CUDA Toolkit cannot enable CUDA in the CPU-only wheel.

## C++ Installation

Download one of the following assets from the [GitHub release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0) and extract it:

- `invergent-0.1.0-cpp-cpu-win-x64.zip`
- `invergent-0.1.0-cpp-cu13-win-x64.zip`

Each includes `include/`, `lib/` and `share/`. The packaged static library does not bundle external native libraries. A consuming project supplies compatible Eigen, Ceres and NLopt packages, including their native dependencies. The CUDA package additionally requires CUDA Toolkit 13.5, cuDSS 1.0 and Ceres built with CUDA and cuDSS support. The release was built with MSVC 19.52 and dynamic MSVC runtime linkage. Use a compatible x64 Release configuration.

### Obtain Native Dependencies

If the required libraries are already installed, use those compatible packages. Otherwise use the manifest and Ceres overlay in the [v0.1.0 source tree](https://github.com/kitisakphengthar13-stack/invergent/tree/v0.1.0). This installs dependencies, not Invergent itself.

From an x64 Visual Studio Developer PowerShell, enter the extracted Invergent source tree (not the binary package). Set `VCPKG_ROOT` to an installed vcpkg directory:

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows
```

For the CUDA dependency set, install compatible CUDA Toolkit and cuDSS development packages, set `cudss_DIR` to the cuDSS CMake configuration directory, then run:

```powershell
$env:VCPKG_KEEP_ENV_VARS = "cudss_DIR"
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows --x-feature=cuda
```

Use separate install trees for CPU and CUDA dependencies when keeping both configurations. The manifest pins the dependency registry and Ceres revision. The default manifest install directory is `vcpkg_installed` in the source tree.

### Integrate with CMake

Create a consuming project containing `main.cpp` (see the [C++ Quick Start](cpp-api.md#quick-start)) and:

```cmake
cmake_minimum_required(VERSION 3.28)
project(InvergentExample LANGUAGES CXX)

find_package(Invergent 0.1.0 CONFIG REQUIRED)
add_executable(example main.cpp)
target_link_libraries(example PRIVATE Invergent::invergent)
```

Use CMake 3.28 or later and Ninja from an x64 Visual Studio Developer PowerShell. From that project directory, set the two paths to the extracted distribution and vcpkg installation tree:

```powershell
$invergent = "C:/path/to/extracted/invergent"
$dependencies = "C:/path/to/source/vcpkg_installed"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$invergent" "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" "-DVCPKG_INSTALLED_DIR=$dependencies" -DVCPKG_TARGET_TRIPLET=x64-windows -DVCPKG_MANIFEST_MODE=OFF
cmake --build build
```

For CUDA, also pass `"-Dcudss_DIR=$env:cudss_DIR"` during configuration and select the matching CUDA dependencies. The package configuration discovers Eigen, NLopt, Ceres and, for CUDA builds, CUDAToolkit.

Make the external dependency runtime DLLs discoverable before running the executable:

```powershell
$env:PATH = "$dependencies/x64-windows/bin;$env:PATH"
```

For native CUDA execution, also make the CUDA and cuDSS runtime DLL directories discoverable. Then run `./build/example.exe`. These native dependencies are not automatically supplied by the C++ archive.

## Building from Source (Optional)

Use this path only if compiling Invergent yourself rather than consuming a published binary.

Requirements: a C++20 compiler, CMake 3.28 or later, Ninja, Git and vcpkg. The supplied presets target Windows with MSVC. Set `VCPKG_ROOT` to the local vcpkg installation.

```powershell
cmake --preset x64-release
cmake --build out/build/x64-release
cmake --install out/build/x64-release
```

For CUDA, install the SDK dependencies and configure `cudss_DIR` as described above:

```powershell
cmake --preset x64-release -B out/build/x64-cuda-release -DINVERGENT_ENABLE_CUDA=ON
cmake --build out/build/x64-cuda-release
cmake --install out/build/x64-cuda-release --prefix out/install/x64-cuda-release
```

The same package integration applies to the resulting installation. Build options are `INVERGENT_ENABLE_CUDA`, `INVERGENT_BUILD_PYTHON`, `INVERGENT_BUILD_TESTS` and `INVERGENT_BUILD_BENCHMARKS` (all default OFF). Source Python builds need a matching interpreter and development headers/libraries, pybind11 and NumPy. Configure `Python_EXECUTABLE` and `pybind11_DIR` for that environment. Tests and benchmarks are optional and not required for application use.

See [Third-Party Notices](../THIRD_PARTY_NOTICES.md) for applicable license and corresponding source information.
