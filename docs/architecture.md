# Architecture

## Overview

Invergent separates inverse problem definition, numerical
optimization, and result representation.

The native C++ implementation is the computational core.
External numerical libraries provide optimization and linear
algebra capabilities. The Python bindings expose the same core without
duplicating its implementation.

## System Architecture

```text
C++ API
    |
    v
Problem Definition
    |
    v
Solver
    |
    v
Numerical Backend
    |
    v
Result
```

Both direct and structured public interfaces use the same
problem representation and solver dispatch.

## Core Modules

| Module | Responsibility |
| --- | --- |
| Problem | Parameter, model, and nonlinear constraint registration, problem validation |
| Parameters | Initial values, bounds, and fixed coordinates |
| Model | Forward model and target observations |
| Differentiation | Residual and Jacobian evaluation |
| Solver | Numerical problem construction and optimization |
| Diagnostics | Solution status and numerical result analysis |
| Result | Estimated parameters, predictions, and residuals |

Modules represent logical responsibilities. Each module does
not necessarily require a separate file or class.

## Source Organization

| File | Responsibility |
| --- | --- |
| `include/invergent/backend.hpp` | Execution backend types and CUDA capability queries |
| `include/invergent/invergent.hpp` | Public entry point |
| `include/invergent/problem.hpp` | Problem definition, parameters, model and constraint registration, and differentiation adapters |
| `include/invergent/solver.hpp` | Solver configuration and public solve interfaces |
| `include/invergent/result.hpp` | Result representation and parameter block access |
| `include/invergent/analysis.hpp` | Public analysis options and results |
| `src/problem.cpp` | Problem validation |
| `src/solver.cpp` | Backend problem construction, optimization, result construction, and observation Jacobian evaluation |
| `src/analysis_internal.hpp` | Internal analysis interface |
| `src/analysis.cpp` | Sensitivity, rank, null-space, and covariance calculations |
| `src/python/bindings.cpp` | Python bindings, NumPy conversion, callback adaptation, and runtime integration |

## Problem Representation

A problem consists of parameter blocks, observation model blocks, regularization blocks, and nonlinear constraint blocks.

Parameter blocks contain initial values and component-wise constraints.

Observation and regularization blocks identify their dependent parameter blocks, target or reference values, model evaluators, weights, and loss configurations.

Nonlinear constraint blocks identify their parameter dependencies, constraint functions, equality or inequality type, and component-wise tolerances. They share the model differentiation implementation but remain separate from the objective.

Parameter dependencies are preserved to retain the underlying sparsity structure.

Only observation models contribute to returned predictions, residuals, and target acceptance.

Direct problems use the same representation.

## Execution Flow

```mermaid
flowchart TD
    A[Problem] --> B[Validate and build native problem]
    B --> C{Optimizer selection}
    C --> G[Ceres least-squares solve]
    C --> H[NLopt scalar objective and constraints]
    G --> D{Usable solution?}
    H --> D
    D -->|Yes| E[Evaluate final models]
    D -->|No| F[Return result]
    E --> I{Analysis requested and evaluation successful?}
    I -->|Yes| J[Evaluate observation Jacobian and analyze]
    I -->|No| F
    J --> F
```

Each solve constructs a native problem using independent working parameter
storage. Target acceptance is evaluated only when requested and final
model evaluation succeeds.

## Numerical Backends

### Ceres Solver

Ceres is the primary optimization backend.

It provides nonlinear least-squares optimization, automatic
and numerical differentiation, interfaces for analytical Jacobians,
parameter constraints, and dense and sparse linear solvers.

Invergent converts forward model outputs into residuals and
maps its problem representation to native Ceres parameter
and residual blocks.

Ceres is the default optimizer and also evaluates the objective and its derivatives for NLopt.

### Eigen

Eigen provides CPU linear algebra and matrix decomposition
capabilities, primarily through Ceres.

Direct Eigen integration provides post-solve parameter analysis through dense Jacobi SVD and sparse QR. Analysis runs on the CPU independently of the optimization backend.

### NLopt

NLopt is a complementary CPU optimizer for derivative-free and gradient-based methods, global search, and nonlinear constraints. Selection is explicit through `SolverOptions::nlopt` using native `nlopt::algorithm` values.

The Ceres problem evaluates the same weighted and robustified objective, including regularization, through `Problem::Evaluate()`. NLopt receives the scalar cost and, when requested, its gradient. Only free parameter coordinates are passed to NLopt; parameter blocks, fixed coordinates, and result ordering remain intact.

Nonlinear constraints use the existing native cost-function adapters without weighting or robust loss. Requested ambient Jacobians are mapped to NLopt's dense row-major constraint Jacobian. Constraint evaluation is separate from the objective and final observation results.

Algorithm-specific bounds and constraint requirements are enforced by NLopt. Unsupported operations are not silently replaced by another method.

## Differentiation

Differentiation is associated with the registered model.

The model adapter converts forward model outputs into residuals
and delegates derivative evaluation to the selected method.

Automatic and numerical differentiation use native Ceres
implementations. Analytical differentiation uses user-defined
Jacobians through a native dynamic cost function. All three methods
share the same model representation and objective configuration.

Differentiation must not alter target observations or the
meaning of the forward model.

## Computational Execution

CPU execution is the default. CUDA acceleration is optional and must be explicitly requested.

CPU and CUDA Ceres execution use the same problem representation and solver implementation. NLopt uses CPU execution exclusively, including in CUDA-enabled builds. Model evaluation and differentiation remain on the CPU.

The CPU backend uses Eigen. The CUDA backend uses CUDA for dense QR and cuDSS for sparse normal Cholesky.

For Ceres, execution backend and linear solver selection are independent configuration choices. NLopt does not use the Ceres linear solver selection.

CUDA integration is specified in [cuda.md](cuda.md).

## Result and Diagnostics

The solver retrieves native termination information and
constructs an Invergent result.

Estimated parameters are flattened only when constructing
the result, while parameter block boundaries are preserved.

Raw predictions and residuals remain distinct from transformed
residuals and optimization objectives.

Convergence, solution usability, target satisfaction, and
parameter identifiability are separate numerical concepts.

Optional post-solve analysis evaluates only observation models at the returned parameters through a separate Ceres problem. It preserves the optimizer's free-coordinate mapping, excludes regularization and nonlinear constraints, and disables robust loss and weighting for the raw Jacobian. The weighted Jacobian is derived using observation weights.

The analysis implementation computes column norms, numerical rank, and optional uncertainty using Eigen. Both Jacobians retain compressed sparse row storage; dense SVD materializes a dense matrix, while sparse QR retains sparsity during rank estimation. Requested covariance matrices are dense. Analysis diagnostics are distinct from optimization and final observation diagnostics.

Ceres execution diagnostics include the requested backend, native linear solver, linear algebra library, iteration count, and timing statistics. NLopt diagnostics include the requested algorithm, native termination code, objective evaluation count, optimization duration, and nonlinear constraint results. Unavailable diagnostics remain unset.

## Python Integration

The Python bindings communicate directly with the native C++ API through
pybind11. Both Python solve interfaces construct or reuse a native
`Problem` and delegate to the same C++ solver.

```text
Python API
    |
    v
pybind11 Extension
    |
    v
Invergent C++ API
```

The binding layer is responsible for NumPy conversion, callable
adaptation, memory ownership, and exception translation. Python callbacks
receive independent read-only arrays and return model outputs or
analytical Jacobians. Models without a Jacobian use native numerical
differentiation. C++ automatic differentiation is not exposed to Python
callables.

The solver receives a copy of the native problem and options before the
GIL is released. Python callbacks acquire the GIL for evaluation. The
binding retains registered callables and returns owned NumPy arrays for
numeric result data.

Numerical optimization and post-solve analysis remain the responsibility
of the C++ implementation.

Python integration is specified in [python-api.md](python-api.md).

## Dependency Responsibilities

| Dependency | Responsibility |
| --- | --- |
| Ceres Solver | Primary numerical optimization |
| Eigen | CPU linear algebra and numerical diagnostics |
| NLopt | Complementary optimization methods |
| CUDA Toolkit | GPU runtime and numerical libraries |
| NVIDIA cuDSS | GPU sparse direct linear solvers |
| pybind11 | C++ and Python interoperability |
| NumPy | Python numeric data representation |
| pytest | Python correctness verification |
| SciPy | Independent numerical references and sparse matrix conversion in tests |
| GoogleTest | C++ correctness verification |
| Google Benchmark | Performance measurement |

Native dependencies are defined in the vcpkg manifest and build
configuration. Python dependencies are installed in the development
Python environment. See [Third-Party Notices](../THIRD_PARTY_NOTICES.md) for
license information.

## Design Constraints

- Preserve separation between problem definition and execution.
- Reuse existing numerical algorithms when suitable.
- Preserve parameter block structure and sparse dependencies.
- Preserve input data and result semantics.
- Keep backend-specific implementation details separate from
  the public problem formulation.
- Do not introduce abstraction layers without a demonstrated
  technical requirement.
- Keep Python bindings independent of numerical implementation.
- Keep testing and benchmarking outside the production library.

The public headers contain Ceres-based differentiation templates and the native NLopt algorithm type. These are intentional dependencies of the current implementation, not a claim of complete backend independence.