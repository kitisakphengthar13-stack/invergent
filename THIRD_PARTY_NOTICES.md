# Third-Party Notices

Invergent's own code is licensed under the [MIT License](LICENSE).
Third-party software retains its respective copyright and license terms.

This document lists the principal dependencies of the source build
and planned Python package. It is not a complete inventory of the
contents of a binary distribution.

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
The Ceres overlay pins its source revision. Other dependency versions
depend on the selected vcpkg registry.

The Invergent manifest does not request the optional NLopt `luksan`
feature. The [vcpkg NLopt port](https://github.com/microsoft/vcpkg/tree/master/ports/nlopt)
controls that feature through `NLOPT_LUKSAN`. Confirm the resolved feature
set before redistributing the library.

GKlib contains files derived from GNU libc, including sorting and getopt
code, under LGPL-2.1-or-later. Its random-number implementation also
contains code under BSD-3-Clause. These terms must be considered for
the compiled components. The [vcpkg GKlib port](https://github.com/microsoft/vcpkg/tree/master/ports/gklib)
uses static linkage on Windows. Review the actual linkage and applicable
source and relinking requirements before binary distribution.

## CUDA Dependencies

| Dependency | License |
| --- | --- |
| NVIDIA CUDA Toolkit 13.5 | [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/archive/13.5.0/eula/index.html) |
| NVIDIA cuDSS 1.0 | [NVIDIA Math Libraries SDK License](https://docs.nvidia.com/cuda/cudss/1.0.0/license.html) |

CUDA runtime and numerical libraries are subject to their applicable
NVIDIA license terms and third-party notices. Only permitted components
may be redistributed under those terms. The CUDA dependencies are not
covered by the Invergent MIT license.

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

Before distributing binaries, record the resolved dependency versions,
build features, linked components, and runtime libraries. Include the
applicable copyright notices and license texts, satisfy source and
relinking requirements where applicable, and verify redistribution
conditions for the selected NVIDIA components.

This inventory does not replace the license texts and notices required
for a release. See [Building Invergent](docs/build.md) for the planned
distribution strategy.
