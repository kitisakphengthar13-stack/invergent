# Validation and Benchmarks

## Release 0.1.0

The Windows x64 release was validated using MSVC, CPython 3.14.10, pybind11 3.1.0 and pytest 9.2.0 on the development machine.

### Native and Python-Enabled Builds

| Configuration | C++ only CTest | Python-enabled CTest |
| --- | ---: | ---: |
| CPU Debug | 113/113 | 114/114 |
| CPU Release | 113/113 | 114/114 |
| CUDA Debug | 121/121 | 122/122 |
| CUDA Release | 121/121 | 122/122 |

CTest counts the entire Python suite as one test. The Python suite contains 31 test functions and 52 collected cases, including parametrized combinations. A separate CMake consumer successfully used the installed library in each of the four native configurations.

### Installed Python Wheels

| Distribution | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| invergent | 50 | 2 | 0 |
| invergent-cu13 | 51 | 1 | 0 |

The skipped cases are specific to the other build configuration. Both wheels passed dependency verification, import, native-library and license inspection, and numerical tests. Installing both distributions produced the expected import error. CUDA availability and numerical execution were validated with development CUDA and cuDSS directories excluded from the process PATH.

After publication, fresh environments installed version 0.1.0 directly from PyPI. Both passed pip check, isolated import and a direct inverse-problem smoke test (expected parameter 3.0; returned 2.99999999). The CUDA test explicitly selected the CUDA backend. All nine GitHub release assets were downloaded and their SHA-256 digests matched the local artifacts. PyPI wheel digests matched the locally validated wheels.

### Numerical Coverage

Tests compare numerical results with analytical solutions and independent SciPy reference calculations where applicable. Coverage includes:

- Direct and structured solves, shared parameters, bounds and fixed coordinates.
- Automatic, numerical and analytical differentiation, weighted and robust objectives, regularization, global and derivative-free optimization, nonlinear constraints and termination semantics.
- Sensitivity, rank, null space and covariance, including nonlinear models and parameters close to bounds.
- Invalid inputs, callback failures and exceptions, unavailable results, memory ownership and multithreaded evaluation.
- CPU/CUDA consistency for dense QR and sparse normal Cholesky.

These counts are not measurements of line or branch coverage or exhaustive validation of every solver option. The tests used isolated environments on the development machine; a separate Windows installation without development tools, other platforms and other Python versions have not been tested.

## Benchmarks

The following historical measurements were recorded before the 0.1.0 release using commit `ebe4f3c` and a later recheck on December 31, 2026. They are retained as reference measurements, not new measurements of the published binary.

Hardware: Intel Core i7-11370H, NVIDIA GeForce RTX 3060 Laptop GPU. Environment: Windows, MSVC, Release, CUDA 13.5, cuDSS 1.0, Google Benchmark 1.10.0. Each value is a median end-to-end solve time from five repetitions. CPU and CUDA used equivalent synthetic models, initial parameters and settings. NLopt and post-solve analysis were disabled.

### Dense QR

| Parameters | CPU (ms) | CUDA (ms) | CPU time / CUDA time |
| ---: | ---: | ---: | ---: |
| 32 | 0.356 | 6.471 | 0.055x |
| 128 | 5.725 | 18.788 | 0.305x |
| 512 | 253.905 | 107.369 | 2.365x |
| 1024 | 2108.716 | 633.418 | 3.329x |

### Sparse Normal Cholesky

| Parameters | CPU (ms) | CUDA (ms) | CPU time / CUDA time |
| ---: | ---: | ---: | ---: |
| 64 | 0.779 | 13.120 | 0.059x |
| 1024 | 8.387 | 25.164 | 0.333x |
| 4096 | 36.701 | 70.336 | 0.522x |
| 16384 | 236.230 | 287.720 | 0.821x |

All reference repetitions passed numerical validation. The maximum absolute parameter error was approximately 1.40e-13. GPU execution was independently verified using NVIDIA Nsight Systems. Peak memory usage was not quantified.

A December 31, 2026 repeat used the same benchmark source and covered all 16 cases in five repetitions. The maximum absolute parameter error was 1.403e-13. Run-to-run variation was observed, particularly for small workloads and sparse CPU solving; no fixed regression acceptance threshold was established. Measurements do not establish a universal CPU/CUDA crossover or performance guarantee for noisy real-world data.

To measure performance on a specific workload, include complete solve time rather than only the native linear solver timing. See [CUDA Acceleration](cuda.md#numerical-behavior-and-performance).
