# CUDA Acceleration

## Overview

Invergent supports optional CUDA acceleration for numerical linear algebra within nonlinear inverse problems.

CUDA execution uses the same problem definition, differentiation methods, solver interface, and result representation as the CPU implementation.

CPU execution remains the default and reference implementation.

## Execution Model

CPU and CUDA execution share the same problem definition, differentiation,
optimization workflow, and result representation.

CUDA accelerates the linear solver through
Ceres Solver. Model evaluation and Jacobian computation remain on the CPU.

NLopt optimization is CPU-only, even in a CUDA-enabled build. Selecting both NLopt and `Backend::CUDA` raises `std::invalid_argument`; nonlinear equality and inequality constraints currently require NLopt.

Data transfers required by the linear solver are managed by Ceres.

Optional post-solve sensitivity, identifiability, and uncertainty analysis runs on the CPU through Ceres observation Jacobian evaluation and Eigen decompositions, including when CUDA is selected for optimization.

## Linear Solvers

The following configurations define the initial CPU and CUDA support.

| Linear solver | CPU backend | CUDA backend |
| --- | --- | --- |
| Dense QR | Eigen | CUDA |
| Sparse Normal Cholesky | Eigen Sparse | CUDA Sparse (cuDSS) |

The execution backend and linear solver are separate configuration choices.

CUDA execution must preserve the parameter block structure and sparsity
of the original problem.

## Execution Policy

- CPU execution is the default.
- CUDA execution must be explicitly requested.
- CUDA capabilities must be validated before execution.
- Unsupported configurations must report an error.
- Silent fallback from CUDA to CPU is not permitted.
- Backend selection must not change the mathematical problem.
- NLopt and nonlinear constraints cannot be executed through the CUDA backend.

Enabling CUDA at build time does not automatically select CUDA at runtime.

## Numerical Behavior

CUDA execution uses double-precision arithmetic.

CPU and CUDA results are not required to be bitwise identical.
Numerical consistency is evaluated using appropriate tolerances,
objective values, residuals, and solution validity.

CUDA acceleration does not guarantee faster execution, improved
convergence, or a more accurate solution.

## Build and Runtime Requirements

CUDA support is controlled by the CMake option
`INVERGENT_ENABLE_CUDA`, which is disabled by default.

The CUDA configuration requires:

- NVIDIA CUDA Toolkit
- NVIDIA cuDSS
- Ceres Solver built with CUDA and cuDSS support
- A compatible NVIDIA GPU and driver for CUDA execution

CPU-only builds must not require CUDA runtime libraries.

## Diagnostics

CUDA build support and runtime availability can be queried through `cuda_status()`.

```cpp
const auto status = invergent::cuda_status();

if (status.available()) {
    // CUDA execution can be requested.
}
```

Results report the requested execution configuration, native linear solver, numerical library, and timing statistics.

Unavailable diagnostics remain unset. Native errors and solver termination information are preserved.

CUDA availability and backend diagnostics do not guarantee GPU kernel execution. Actual GPU activity is verified through profiling.

## Implementation Boundaries

The initial CUDA implementation does not include:

- Custom optimization algorithms or CUDA kernels.
- GPU execution of user-defined model callbacks.
- GPU-based automatic or numerical differentiation.
- GPU-resident public parameter and result interfaces.
- Multi-GPU execution.

Additional CUDA capabilities require separate design and validation.

## Validation

CUDA support is considered implemented when:

- CPU-only builds continue to pass the existing tests.
- CUDA-enabled builds support CPU execution.
- Dense QR and Sparse Normal Cholesky execute through their CUDA backends.
- CPU and CUDA solutions satisfy numerical consistency tests.
- Unavailable CUDA configurations report errors without silent fallback.
- GPU execution is verified independently of backend configuration.

Performance evaluation must include complete solve time, including
model evaluation, Jacobian computation, and data transfers.