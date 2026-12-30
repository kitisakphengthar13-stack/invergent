# Testing and Validation

## Test Organization

Invergent separates dependency verification, public API testing,
numerical validation, and performance evaluation.

| Location | Purpose |
| --- | --- |
| `tests/cpp/dependencies.cpp` | External dependency verification. |
| `tests/cpp/inversion.cpp` | C++ API and numerical correctness. |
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
- Automatic and numerical differentiation.
- Solver configuration and native defaults.
- Repeated solves without modifying initial parameters.
- Parameter block identification and result ordering.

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

## Error and Boundary Testing

Validation must cover:

- Invalid parameter and target dimensions.
- Invalid bounds and initial values.
- Invalid parameter identifiers and fixed indices.
- Invalid solver options and acceptance tolerances.
- Non-finite model outputs.
- Failed model evaluations.
- Exceptions raised by user-defined models.
- Problems with no model blocks.
- Problems with all parameters fixed.

Unavailable result fields must retain their documented optional state.

Original exceptions and solver diagnostics must be preserved.

## CUDA Testing

CUDA validation requires both CPU-only and CUDA-enabled builds.

Tests must verify:

- CPU execution within a CUDA-enabled build.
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

Benchmarks use Google Benchmark for native C++ performance evaluation.

Benchmark problems must vary parameter count, residual count,
problem structure, and Jacobian sparsity.

Measurements include:

- End-to-end solve time.
- Model and Jacobian evaluation time.
- Linear solver time.
- Iteration count.
- Peak host and device memory usage, where measurable.

CPU and CUDA comparisons must use equivalent mathematical problems,
solver settings, and numerical acceptance criteria.

Performance reports must record hardware, software versions,
build configuration, and problem dimensions.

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