# Architecture

## Overview

Invergent separates inverse problem definition, numerical
optimization, and result representation.

The native C++ implementation is the computational core.
External numerical libraries provide optimization and linear
algebra capabilities. The planned Python bindings will expose the same
core without duplicating its implementation.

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
problem representation and solver implementation.

## Core Modules

| Module | Responsibility |
| --- | --- |
| Problem | Parameter and model registration, problem validation |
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
| `include/invergent/problem.hpp` | Problem definition, parameters, model registration, and differentiation adapters |
| `include/invergent/solver.hpp` | Solver configuration and public solve interfaces |
| `include/invergent/result.hpp` | Result representation and parameter block access |
| `src/problem.cpp` | Problem validation |
| `src/solver.cpp` | Backend problem construction, optimization, and result construction |

Additional files and modules should be introduced when their
responsibilities justify independent implementations.

## Problem Representation

A problem consists of parameter blocks, observation model blocks, and regularization blocks.

Parameter blocks contain initial values and component-wise constraints.

Observation and regularization blocks identify their dependent parameter blocks, target or reference values, model evaluators, weights, and loss configurations.

Both block types use the same differentiation implementation and native residual block construction.

Parameter dependencies are preserved to retain the underlying sparsity structure.

Only observation models contribute to returned predictions, residuals, and target acceptance.

Direct problems use the same representation.

## Execution Flow

```mermaid
flowchart TD
    A[Problem] --> B[Validate and build native problem]
    B --> C[Validate options and solve]
    C --> D{Usable solution?}
    D -->|Yes| E[Evaluate final models]
    D -->|No| F[Return result]
    E --> F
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

The initial implementation uses Ceres directly. A general
backend abstraction is not required at this stage.

### Eigen

Eigen provides CPU linear algebra and matrix decomposition
capabilities, primarily through Ceres.

Direct Eigen integration may be used for numerical diagnostics
and parameter analysis when required.

### NLopt

NLopt is a planned complementary optimization backend for
derivative-free methods, global search, and nonlinear
constraints.

Its integration must preserve the inverse problem formulation
and the public result semantics.

Backend-specific requirements must remain explicit. Unsupported
operations must not be silently replaced by another method.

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

Both execution backends use the same problem representation and Ceres solver implementation. Model evaluation and differentiation remain on the CPU.

The CPU backend uses Eigen. The CUDA backend uses CUDA for dense QR and cuDSS for sparse normal Cholesky.

Execution backend and linear solver selection are independent configuration choices.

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

Parameter sensitivity and uncertainty analysis are planned
extensions of the diagnostics responsibilities.

Execution diagnostics include the requested backend, native linear solver, linear algebra library, iteration count, and solver timing statistics. Unavailable diagnostics remain unset.

## Python Integration

The planned Python bindings will communicate directly with the native
C++ API through pybind11.

```text
Python API
    |
    v
pybind11 Extension
    |
    v
Invergent C++ API
```

The binding layer is responsible for type conversion,
callable adaptation, memory ownership, exception translation,
and Python runtime requirements.

Numerical optimization remains the responsibility of the
C++ implementation.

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
| GoogleTest | C++ correctness verification |
| Google Benchmark | Performance measurement |

Transitive dependencies remain the responsibility of their
respective upstream libraries unless directly required by
Invergent.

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

The initial public headers contain Ceres-based differentiation
templates. This is an intentional dependency of the current
implementation, not a claim of complete backend independence.