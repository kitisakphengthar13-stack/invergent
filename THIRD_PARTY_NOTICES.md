# Third-Party Notices

Invergent's own code is licensed under the [MIT License](LICENSE).
Third-party software retains its respective copyright and license terms.

This document lists the principal dependencies of the source build
and the locally validated Windows x64 Python wheels. The license
files in licenses/ accompany the native installation and wheels.

## Native Dependencies

| Dependency | License | Source |
| --- | --- | --- |
| Eigen | MPL-2.0; additional file-specific terms may apply | [Licensing FAQ](https://libeigen.gitlab.io/pages/licensing_faq/) |
| Ceres Solver | BSD-3-Clause; additional file-specific terms apply | [License at the pinned revision](https://github.com/ceres-solver/ceres-solver/blob/c32e2b0f0fbb9e0b6b523b7e6282a6ea32544f08/LICENSE) |
| NLopt | MIT when built without Luksan; LGPL-2.1-or-later when Luksan is enabled | [COPYING](https://github.com/stevengj/nlopt/blob/v2.11.0/COPYING) |
| Abseil | Apache-2.0 | [LICENSE](https://github.com/abseil/abseil-cpp/blob/master/LICENSE) |
| METIS | Apache-2.0 | [LICENSE](https://github.com/KarypisLab/METIS/blob/master/LICENSE) |
| GKlib | Apache-2.0 with LGPL-2.1-or-later and BSD-3-Clause components | [LICENSE](https://github.com/KarypisLab/GKlib/blob/master/LICENSE.txt), [component licenses](https://github.com/KarypisLab/GKlib/blob/master/LICENSES.md) |

Abseil, METIS, and GKlib are dependencies of the Ceres dependency chain.
The Ceres overlay pins its source revision. The manifest pins the vcpkg registry baseline
97085b00efdb109e522b6a19ee6261358b3a7b31. The validated native versions
are Eigen 5.0.1, Ceres 2.3.0-dev-20261221, NLopt 2.11.0, Abseil
20260817.0, METIS 2025-07-04 port 2, and GKlib 2025-07-06 port 1.

The Invergent manifest does not request the optional NLopt `luksan`
feature. The [vcpkg NLopt port](https://github.com/microsoft/vcpkg/tree/master/ports/nlopt)
controls that feature through `NLOPT_LUKSAN`. The inspected Debug and Release NLopt build caches have
NLOPT_LUKSAN=OFF. Component notices are included in
licenses/nlopt-components.txt.

GKlib contains GNU libc-derived sorting, getopt and regex code under
LGPL-2.1-or-later and additional component-specific notices. The Windows
vcpkg GKlib port builds static GKlib linked into the shared METIS DLL.
The original component notices are included in licenses/gklib-components.txt.
The Ceres component notices are included in licenses/ceres-components.txt.

## CUDA Dependencies

| Dependency | License |
| --- | --- |
| NVIDIA CUDA Toolkit 13.5 | [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/archive/13.5.0/eula/index.html) |
| NVIDIA cuDSS 1.0 | [NVIDIA Math Libraries SDK License](https://docs.nvidia.com/cuda/cudss/1.0.0/license.html) |

The CUDA wheel does not redistribute NVIDIA DLLs or SDK headers. It
requires NVIDIA's runtime packages through pip, subject to their own
license terms. Native CUDA consumers obtain toolkit and cuDSS separately.
The CUDA dependencies are not covered by the Invergent MIT license.

## Development and Python Dependencies

| Dependency | Use | License |
| --- | --- | --- |
| GoogleTest | Tests | [BSD-3-Clause](https://github.com/google/googletest/blob/main/LICENSE) |
| Google Benchmark | Benchmarks | [Apache-2.0](https://github.com/google/benchmark/blob/main/LICENSE) |
| pybind11 | Python binding build dependency | [BSD-3-Clause](https://github.com/pybind/pybind11/blob/master/LICENSE) |
| NumPy | Python runtime dependency | [BSD-3-Clause and component licenses](https://github.com/numpy/numpy/blob/main/doc/source/license.rst) |
| pytest | Python tests | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| SciPy | Python numerical reference tests | [BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |

## Binary Distribution

Both repaired Python wheels bundle Ceres, Abseil, NLopt, METIS with
GKlib, and msvcp140.dll. Eigen and pybind11 contribute compiled header
code. NumPy and the NVIDIA runtime packages are separate dependencies.

The msvcp140.dll in both wheels is unmodified and was verified against
the installed Visual Studio 2026 x64 Redistributable directory.
Redistribution is subject to the
[Microsoft Visual Studio redistribution terms](https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution).

### Corresponding Source and Replacement

The pinned sources for the LGPL-containing METIS/GKlib combination and
MPL-covered Eigen are prepared as release materials:

- gklib.tar.gz (6e7951358fd896e2abed7887196b6871aac9f2f8)
- metis.tar.gz (a6e6a2cfa92f93a3ee2971ebc9ddfc3b0b581ab2)
- eigen3.tar.gz (5.0.1)
- vcpkg-ports.zip (port recipes, patches and x64-windows triplet)

The source archives were verified against the SHA-512 values in the
pinned ports. The port recipes and patches permit rebuilding the combined
METIS library using the pinned vcpkg registry and x64-windows triplet.
Use the same Release configuration. For an installed repaired wheel,
the corresponding METIS DLL is located in invergent.libs or
invergent_cu13.libs. An interface-compatible rebuilt METIS DLL can
replace it using the installed DLL filename. The Invergent MIT license
does not restrict modification or reverse engineering for debugging
such modifications.

Publish the corresponding source and build materials with the binary
release and make them accessible to all binary recipients. The
planned location for version 0.1.0 is
https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0
(unpublished at the time of validation). The project must meet the
applicable source-access and relinking terms when distributing binaries,
including through PyPI. See [LGPL-2.1](licenses/LGPL-2.1.txt) and the
MPL text in [Eigen's license notices](licenses/eigen3.txt).

The wheel license files identify the applicable third-party terms.
Invergent's own source remains MIT licensed. See
[Building Invergent](docs/build.md) for packaging details.
