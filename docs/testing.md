# Testing and Validation

## Test Organization

Invergent separates dependency verification, public API testing,
numerical validation, and performance evaluation.

| Location | Purpose |
| --- | --- |
| `tests/cpp/dependencies.cpp` | External dependency verification. |
| `tests/cpp/inversion.cpp` | C++ API and numerical correctness. |
| `tests/cpp/analysis.cpp` | Post-solve sensitivity, identifiability, and uncertainty analysis. |
| `tests/python/` | Python bindings and integration testing. |
| `benchmarks/` | Computational performance evaluation. |

C++ tests use GoogleTest and are executed through CTest.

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
- Nonzero rank deficiency, zero-weight and all-fixed Jacobians, multidimensional orthonormal null-space bases, and fixed or reordered coordinates.
- Estimated noise variance with weighted observations, zero estimated variance, inactive bounds, insufficient residual degrees of freedom, and unavailable uncertainty for nonconverged estimates.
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

Python tests must exercise the installed package in an isolated
Python environment.

Coverage includes:

- Package import and public API availability.
- Direct and structured problem solving.
- NumPy input and output conversion.
- Python model callbacks.
- Numerical consistency with equivalent C++ problems.
- Exception propagation.
- Memory ownership and object lifetime.
- Multithreaded callback execution.
- CPU and CUDA execution when available.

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

The Phase 7 source commit `401ce0c` adds 20 C++ test cases for NLopt optimization and nonlinear constraints. All four configurations passed on the development machine as reported by the project author:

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

These results cover the implemented analysis cases, not exhaustive statistical validation. The benchmark reference results remain from Phase 4; no Phase 8 performance measurements are claimed.

## Core Baseline Verification

The core verification commit `a613487` expands the existing C++ tests without changing production code, dependencies, or public API contracts.

It adds 11 inversion tests on all configurations and 11 analysis tests on CPU-only builds (12 on CUDA-enabled builds), and strengthens existing numerical and exception assertions.

All four configurations passed on the development machine as reported by the project author:

| Configuration | Dependency tests | Inversion tests | Analysis tests | CTest result |
| --- | ---: | ---: | ---: | ---: |
| CPU Debug | 3 | 78 | 30 | 111/111 |
| CPU Release | 3 | 78 | 30 | 111/111 |
| CUDA Debug | 5 | 82 | 32 | 119/119 |
| CUDA Release | 5 | 82 | 32 | 119/119 |

The expanded suite covers normal execution, invalid inputs, numerical boundaries, callback failures, model ownership, and integration across the supported execution and analysis paths. Test counts are not a measurement of line or branch coverage, and no exhaustive validation of all native algorithms or option combinations is claimed.

Functional and numerical baseline verification passed. Performance regression measurements against the Phase 4 reference results remain pending. Python bindings and their tests remain planned.

## Validation Matrix

| Configuration | Required validation |
| --- | --- |
| CPU Debug | C++ correctness and error handling. |
| CPU Release | C++ correctness and numerical consistency. |
| CUDA Debug | CPU and CUDA correctness. |
| CUDA Release | Numerical consistency and performance. |
| Python CPU | Bindings and numerical correctness. |
| Python CUDA | Bindings and CUDA integration. |

Configurations must pass their applicable correctness tests before
being considered supported.

Performance improvements must not compromise numerical correctness
or the documented API contract.