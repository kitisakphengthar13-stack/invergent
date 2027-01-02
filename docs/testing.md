# Testing and Validation

## Test Organization

Invergent separates dependency verification, public API testing,
numerical validation, and performance evaluation.

| Location | Purpose |
| --- | --- |
| `tests/cpp/dependencies.cpp` | External dependency verification. |
| `tests/cpp/inversion.cpp` | C++ API and numerical correctness. |
| `tests/cpp/analysis.cpp` | Post-solve sensitivity, identifiability, and uncertainty analysis. |
| `tests/python/test_inversion.py` | Python bindings and integration testing. |
| `benchmarks/` | Computational performance evaluation. |

C++ tests use GoogleTest. Python tests use pytest, with NumPy and SciPy
for array checks and independent numerical references. CTest executes
both suites when the respective build options are enabled.

## Dependency Testing

Dependency tests verify that the required numerical libraries are
available and operational.

The current tests cover Eigen, NLopt, Ceres CPU, Ceres CUDA, and cuDSS.

Passing dependency tests does not establish the correctness of the
Invergent implementation.

## C++ API Testing

The public API must be tested for:

- Direct and structured problem construction.
- Multiple parameter blocks and shared parameters.
- Parameter bounds and fixed parameters.
- Automatic, numerical, and analytical differentiation.
- Analytical Jacobian layout and parameter block dimensions.
- Mixed differentiation methods within a single problem.
- Solver configuration and native defaults.
- Repeated solves without modifying initial parameters.
- Parameter block identification and result ordering.
- Compile-time verification that parameter block views are accessible from mutable and const lvalue results, but not from rvalues.
- Weighted observations and zero-weight components.
- Robust loss functions and residual block semantics.
- Regularization with shared parameter blocks.
- Combined objective evaluation across CPU and CUDA backends.
- NLopt derivative-free, gradient-based, and global search methods.
- Mixed differentiation, weighted and robust objective consistency, and regularization with NLopt.
- Scalar and vector-valued nonlinear constraints, including analytical Jacobians and shared or fixed coordinates.
- Feasible and infeasible fully fixed problems and infeasible constraints with free coordinates.
- NLopt subsidiary optimizer and population configuration compared with an equivalent native NLopt configuration.
- NLopt termination codes, absolute and objective stopping criteria, evaluation and time limits, and unavailable Ceres-specific diagnostics.
- Problem copy and move behavior with owned model callables.
- Multithreaded model evaluation and preservation of callback exceptions.

Both Dense QR and Sparse Normal Cholesky must be validated.

## Numerical Validation

Test problems should use analytical solutions or independently
established numerical references where available.

Validation must consider:

- Estimated parameter values.
- Predicted model outputs.
- Residual values and objective cost.
- Parameter constraint satisfaction.
- Solver termination and solution usability.
- Target acceptance.

Floating-point comparisons must use tolerances appropriate to the
problem scale and conditioning.

For problems without a unique solution, validation must not require
recovery of a particular parameter vector.

The following problem categories must be covered:

- Linear and nonlinear inverse problems.
- Overdetermined and underdetermined problems.
- Bounded and fixed-parameter problems.
- Inconsistent observations and best-fit estimation.
- Rank-deficient and poorly conditioned problems.

Tests must distinguish numerical convergence from exact target recovery.

## Parameter Analysis Testing

The analysis tests cover:

- Disabled-by-default analysis and observation Jacobian ordering.
- Raw and weighted Jacobians, column sensitivities, and zero weights.
- Dense SVD and sparse QR rank and covariance calculations, including explicit rank thresholds, numerical singular values, condition numbers, and covariance coordinate ordering.
- Covariance and observation Jacobian values at the estimated parameters of a nonlinear model with weighted observations, compared with analytical references for both rank methods.
- Nonzero rank deficiency, zero-weight and all-fixed Jacobians, multidimensional orthonormal null-space bases, and fixed or reordered coordinates.
- Estimated noise variance with weighted observations, zero estimated variance, inactive bounds, insufficient residual degrees of freedom, and unavailable uncertainty for nonconverged estimates.
- Available covariance for parameters close to, but not at, either bound for both rank methods.
- Observation-only analysis in problems with regularization, robust loss, or nonlinear constraints; unavailable covariance in these cases and at active bounds.
- Automatic, numerical, and analytical differentiation, including mixed methods and derivative-free NLopt optimization.
- Preservation of optimization results when analysis is enabled, including coordinates used only by regularization.
- Invalid analysis options, callback exceptions, Jacobian evaluation failure diagnostics, and skipped analysis when a solution or final observations are unavailable.
- Post-solve analysis after CUDA optimization and CPU/CUDA sparse analysis consistency in CUDA-enabled builds.

## Error and Boundary Testing

Validation must cover:

- Invalid parameter and target dimensions.
- Invalid bounds and initial values, including non-finite values and mismatched upper-bound dimensions.
- Invalid parameter identifiers and fixed indices, duplicate and reordered fixed coordinates, and unreferenced parameter blocks.
- Invalid solver options, execution and algorithm enum values, non-finite NLopt stopping options and target acceptance tolerances.
- Non-finite model outputs.
- Failed model evaluations.
- Incomplete model outputs and analytical Jacobians, including explicitly non-finite analytical derivatives.
- Unsuccessful analytical Jacobian evaluations.
- Exceptions raised by user-defined models.
- Problems with no model blocks.
- Problems with all parameters fixed.
- Invalid observation weights and robust loss configurations.
- Invalid regularization registration.
- Exception propagation from regularization models.
- Invalid nonlinear constraint registrations, unsupported algorithm configurations, missing NLopt stopping criteria, and unbounded global search.
- NLopt objective and constraint evaluation failures, incomplete constraint outputs and Jacobians, and preservation of callback exceptions.

Unavailable result fields must retain their documented optional state.

Original exceptions and solver diagnostics must be preserved.

## CUDA Testing

CUDA validation requires both CPU-only and CUDA-enabled builds.

Tests must verify:

- CPU execution within a CUDA-enabled build, including NLopt.
- Rejection of NLopt with `Backend::CUDA`.
- CUDA Dense QR execution.
- cuDSS Sparse Normal Cholesky execution.
- Numerical consistency between CPU and CUDA results.
- Explicit errors for unavailable CUDA configurations.
- Preservation of model structure and solver behavior.

GPU execution must be verified independently of build configuration
and dependency availability.

## Python Testing

The source-build Python suite imports the extension from the build
directory through CTest. It contains 30 test functions and 51 cases
including parametrized combinations.

Coverage includes:

- Default options, direct and structured solves, and shared parameter blocks.
- Numerical and analytical differentiation, bounds, and fixed parameters.
- Weighted observations, zero weights, robust loss, and regularization.
- NLopt derivative-free optimization and nonlinear constraint callbacks.
- Comparison with analytical solutions and SciPy nonlinear least squares,
  robust fitting, and constrained optimization.
- Observation Jacobians, sensitivity, rank deficiency, null space, and
  known and estimated uncertainty.
- Invalid input and callback dimensions, invalid initial values, and
  block identifiers.
- Non-contiguous NumPy inputs, callback and result array ownership,
  exception type and traceback preservation, repeated solves, and
  multithreaded solver configuration.
- CPU-only CUDA rejection, CUDA build and device checks, and numerical
  consistency for CUDA Dense QR and Sparse Normal Cholesky.

The CUDA execution cases are skipped in CPU-only builds. CUDA-enabled
builds explicitly require an available CUDA device when run through
CTest; the CPU-only rejection case is skipped in those builds.

Installed-wheel validation and publication verification are recorded in
Phases 10 and 11. Testing used isolated Python environments on the
Windows development machine; a separate machine without development
tools was not tested.

## Benchmarks

Native performance benchmarks use Google Benchmark and exercise the public Invergent API.

The benchmark suite includes:

- Dense nonlinear inverse problems.
- Sparse nonlinear inverse problems with a two-dimensional grid structure.

CPU and CUDA configurations use equivalent models, initial parameters, solver settings, and numerical acceptance criteria.

Measurements include:

- End-to-end solve time.
- Native solver time.
- Linear solver time.
- Residual and Jacobian evaluation time.
- Solver iterations and linear solver calls.
- Parameter error and final objective value.

Peak host and device memory usage may be measured separately.

### Reference Results

These measurements were recorded using the Phase 4 implementation (commit `ebe4f3c`).

Hardware: Intel Core i7-11370H and NVIDIA GeForce RTX 3060 Laptop GPU.

Environment: Windows, MSVC, Release build, CUDA 13.5, cuDSS 1.0, and Google Benchmark 1.10.0.

The following results represent median end-to-end solve times from five repetitions using the CUDA-enabled Release executable.

#### Dense QR

| Parameters | CPU (ms) | CUDA (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 0.356 | 6.471 | 0.055x |
| 128 | 5.725 | 18.788 | 0.305x |
| 512 | 253.905 | 107.369 | 2.365x |
| 1024 | 2108.716 | 633.418 | 3.329x |

#### Sparse Normal Cholesky

| Parameters | CPU (ms) | CUDA (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 64 | 0.779 | 13.120 | 0.059x |
| 1024 | 8.387 | 25.164 | 0.333x |
| 4096 | 36.701 | 70.336 | 0.522x |
| 16384 | 236.230 | 287.720 | 0.821x |

Speedup is calculated as CPU time divided by CUDA time.

All benchmark repetitions completed without numerical validation errors. The maximum absolute parameter error was approximately 1.40e-13.

These results describe the tested workloads and hardware. They do not establish a universal backend selection threshold.

GPU execution was independently verified using NVIDIA Nsight Systems. Peak memory usage was not quantified in this benchmark report.

## Phase 7 Validation

The Phase 7 source commit `401ce0c` adds 20 C++ test cases for NLopt optimization and nonlinear constraints. Recorded results on the development machine:

| Configuration | CTest result |
| --- | ---: |
| CPU Debug | 70/70 |
| CPU Release | 70/70 |
| CUDA Debug | 76/76 |
| CUDA Release | 76/76 |

These results establish the tested capabilities, not exhaustive validation of every NLopt algorithm or algorithm-specific option. The benchmark reference results above remain measurements from Phase 4; no Phase 7 performance measurements are claimed.

## Phase 8 Validation

Phase 8 adds 19 analysis tests to CPU builds and 20 to CUDA-enabled builds. At source commit `e862b3b`, all four configurations passed on the development machine as reported by the project author:

| Configuration | CTest result |
| --- | ---: |
| CPU Debug | 89/89 |
| CPU Release | 89/89 |
| CUDA Debug | 96/96 |
| CUDA Release | 96/96 |

These results cover the implemented analysis cases, not exhaustive statistical validation. Subsequent performance measurements are recorded under Core Baseline Verification.

## Core Baseline Verification

The core verification commit `a613487` expands the existing C++ tests without changing production code, dependencies, or public API contracts.

It adds 11 inversion tests on all configurations and 11 analysis tests on CPU-only builds (12 on CUDA-enabled builds), and strengthens existing numerical and exception assertions.

The initial suite passed 111 tests in each CPU-only configuration and 119 in each CUDA-enabled configuration. Commit `52a6053` adds two analysis tests covering nonlinear covariance and uncertainty for parameters near either bound without reaching it, using both dense SVD and sparse QR.

Commit `d1220a3` restricts parameter block access to lvalue results and adds four compile-time assertions. These assertions do not add CTest cases.

All four configurations passed at commit `52a6053` and again at commit `d1220a3`. Recorded results on the development machine:

| Configuration | Dependency tests | Inversion tests | Analysis tests | CTest result |
| --- | ---: | ---: | ---: | ---: |
| CPU Debug | 3 | 78 | 32 | 113/113 |
| CPU Release | 3 | 78 | 32 | 113/113 |
| CUDA Debug | 5 | 82 | 34 | 121/121 |
| CUDA Release | 5 | 82 | 34 | 121/121 |

The expanded suite covers normal execution, invalid inputs, numerical boundaries, callback failures, model ownership, and integration across the supported execution and analysis paths. Test counts are not a measurement of line or branch coverage, and no exhaustive validation of all native algorithms or option combinations is claimed.

### Performance Regression

Benchmark results recorded on 2026-12-31 use the CUDA-enabled Release executable with Google Benchmark 1.10.0. The benchmark source is unchanged from Phase 4. NLopt and post-solve analysis are disabled in these workloads.

The full run covered 16 cases with five repetitions each. The following tables compare median end-to-end solve times against the Phase 4 reference. Positive changes indicate increased solve time.

#### Dense QR

| Parameters | Phase 4 CPU (ms) | Phase 8 CPU (ms) | CPU change | Phase 4 CUDA (ms) | Phase 8 CUDA (ms) | CUDA change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0.356 | 0.368 | +3.39% | 6.471 | 7.590 | +17.29% |
| 128 | 5.725 | 5.757 | +0.56% | 18.788 | 19.547 | +4.04% |
| 512 | 253.905 | 260.970 | +2.78% | 107.369 | 111.266 | +3.63% |
| 1024 | 2108.716 | 2123.569 | +0.70% | 633.418 | 658.717 | +3.99% |

#### Sparse Normal Cholesky

| Parameters | Phase 4 CPU (ms) | Phase 8 CPU (ms) | CPU change | Phase 4 CUDA (ms) | Phase 8 CUDA (ms) | CUDA change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.779 | 0.751 | -3.61% | 13.120 | 13.006 | -0.87% |
| 1024 | 8.387 | 8.556 | +2.02% | 25.164 | 24.837 | -1.30% |
| 4096 | 36.701 | 63.380 | +72.69% | 70.336 | 69.817 | -0.74% |
| 16384 | 236.230 | 241.407 | +2.19% | 287.720 | 278.852 | -3.08% |

All 80 benchmark repetitions completed without reported numerical validation errors. The maximum absolute parameter error was 1.403e-13. All repetitions reported four solver iterations and four linear solves.

#### Repeat Measurements

The two cases with the largest observed increases were repeated five times using the same executable.

| Case | Phase 4 (ms) | Initial run (ms) | Recheck (ms) | Recheck change |
| --- | ---: | ---: | ---: | ---: |
| Dense QR CUDA, 32 parameters | 6.471 | 7.590 | 6.985 | +7.94% |
| Sparse CPU, 4096 parameters | 36.701 | 63.380 | 38.517 | +4.95% |

The coefficient of variation for Sparse CPU at 4096 parameters decreased from 24.75% to 8.01%. All ten recheck repetitions completed without numerical validation errors, with four solver iterations and four linear solves each.

The recheck indicates substantial run-to-run variation. The model adapter has additional work for incomplete-output detection and optional observation weighting compared with Phase 4, but its individual performance cost has not been isolated. System telemetry and interleaved Phase 4 and Phase 8 measurements are unavailable. No fixed regression acceptance threshold was established before measurement, so these results do not prove that performance is unchanged or establish a definitive cause for the differences.

### Baseline Status

Native baseline verification is complete for the four tested CPU and CUDA configurations. The recorded performance differences do not establish a regression requiring a source-code change. The subsequent Python binding validation is recorded below.
Subsequent distribution validation is recorded under Phase 10.

## Phase 9 Validation

Commit `828cb51` adds the pybind11 extension and Python integration tests.
All four Python-enabled configurations passed on the development machine
as reported by the project author. The environment used Windows x64,
MSVC, Python 3.14.10, pybind11 3.1.0, and pytest 9.2.0.

| Configuration | C++ tests | Python passed | Python skipped | CTest result |
| --- | ---: | ---: | ---: | ---: |
| CPU Debug | 113 | 49 | 2 | 114/114 |
| CPU Release | 113 | 49 | 2 | 114/114 |
| CUDA Debug | 121 | 50 | 1 | 122/122 |
| CUDA Release | 121 | 50 | 1 | 122/122 |

CTest registers the Python suite as one test; the Python counts describe
individual pytest cases. The counts reflect the source suite and the
reported successful runs. These results cover development builds, not
installed wheels, and do not establish Python callback performance or
exhaustive runtime compatibility.

## Phase 10 Validation

The native CMake installation and Python wheel distribution were built
on Windows x64 using MSVC, Python 3.14.10, pybind11 3.1.0 and pytest 9.2.0.
The source test matrix was repeated after the packaging fixes.

| Configuration | C++ only CTest | Python-enabled CTest |
| --- | ---: | ---: |
| CPU Debug | 113/113 | 114/114 |
| CPU Release | 113/113 | 114/114 |
| CUDA Debug | 121/121 | 122/122 |
| CUDA Release | 121/121 | 122/122 |

Installed CMake packages were consumed from a separate CMake project
in all four native configurations. License installation was verified.

| Installed wheel | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| CPU | 50 | 2 | 0 |
| CUDA | 51 | 1 | 0 |

Both repaired wheels passed pip check, metadata and DLL inspection,
isolated import, and the Python test suite. The CUDA wheel reported
build support and runtime availability with the development CUDA and
cuDSS paths excluded from the test process PATH. Installing both
distributions in a separate environment produced the expected import
error. This does not establish compatibility on a separate Windows
installation or every Python version. No new performance claim is made.

## Phase 11 Validation

Version 0.1.0 was published to GitHub and PyPI. The published PyPI
wheel SHA-256 digests matched the locally validated wheels. All nine
GitHub release assets were downloaded and their SHA-256 digests matched
the local release artifacts.

Fresh Python 3.14 environments were used to install each distribution
from PyPI. Both installations passed pip check and isolated import,
and recovered the expected parameter 3.0 from a direct inverse problem.
The CPU build reported CUDA support disabled. The CUDA build reported
CUDA support and runtime availability, and the test explicitly selected
the CUDA backend. The test process PATH excluded the development CUDA
and cuDSS directories.

These are post-publication smoke tests on the development machine,
not an additional full test matrix or validation of other platforms
and Python versions.

## Validation Matrix

| Configuration | Required validation |
| --- | --- |
| CPU Debug | C++ correctness and error handling. |
| CPU Release | C++ correctness and numerical consistency. |
| CUDA Debug | CPU and CUDA correctness. |
| CUDA Release | Numerical consistency and performance. |
| Python CPU Debug and Release | Bindings and numerical correctness. |
| Python CUDA Debug and Release | Bindings and CUDA integration. |
| Installed CPU and CUDA wheels | Installation, dependency resolution, import, and numerical correctness in isolated environments. |

Configurations must pass their applicable correctness tests before
being considered supported.

Performance improvements must not compromise numerical correctness
or the documented API contract.