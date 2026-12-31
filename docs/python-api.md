# Python API

## Overview

This document specifies the planned pybind11 bindings. The Python API
and examples are not yet implemented. Problem validation, differentiation,
optimization, and result evaluation remain in the C++ implementation.
The bindings follow the numerical contract in [cpp-api.md](cpp-api.md).

## Public Interface

The initial Python package will expose the following objects.

| Object | Description |
| --- | --- |
| `Backend` | CPU and CUDA execution backend selection. |
| `CudaStatus` | CUDA build support and runtime availability. |
| `cuda_status` | Queries native CUDA availability. |
| `Parameters` | Initial values, bounds, and fixed parameter indices. |
| `Problem` | Parameter blocks, forward models, target values, and nonlinear constraints. |
| `LinearSolver` | Linear solver selection. |
| `SolverOptions` | Solver configuration and acceptance tolerances. |
| `NloptOptions` | Planned exposure of native NLopt algorithm and stopping options. |
| `Result` | Estimated parameters and solver diagnostics. |
| `solve` | Solves a direct or structured inverse problem. |
| `Loss` | Robust loss selection. |
| `RobustLoss` | Robust loss configuration. |
| `ModelOptions` | Model weights and loss configuration. |
| `RankMethod`, `AnalysisOptions`, `UncertaintyOptions` | Planned exposure of native post-solve analysis configuration. |
| `SparseJacobian`, `AnalysisResult`, `UncertaintyResult` | Planned exposure of native analysis results. |

## Direct Interface

A single forward model can be solved without explicitly constructing
a `Problem`.

```python
import invergent as inv

def model(x):
    return [x[0] ** 2]

result = inv.solve(
    model=model,
    target=[25.0],
    parameters=inv.Parameters(initial=[2.0]),
)

print(result.parameters)
```

## Structured Interface

The structured interface supports multiple parameter blocks, multiple
forward models, and shared parameters.

```python
import invergent as inv

problem = inv.Problem()

a = problem.add_parameters(inv.Parameters(initial=[1.0]))
b = problem.add_parameters(inv.Parameters(initial=[2.0]))

problem.add_model(
    parameters=[a, b],
    target=[5.0, 6.0],
    model=lambda x, y: [x[0] + y[0], x[0] * y[0]],
)

result = inv.solve(problem)

print(result.parameter_block(a))
print(result.parameter_block(b))
```

This example has two solutions: `(2, 3)` and `(3, 2)`. The returned
estimate depends on the initial values and optimization path.

Parameter identifiers and model registration order follow the C++ API.

## Data Representation

- Numeric inputs accept Python sequences and one-dimensional NumPy arrays.
- Parameter values and model outputs use double precision.
- Parameter indices are zero-based.
- Numeric result arrays are returned as NumPy arrays.
- Unavailable optional result values are represented by `None`.
- Input arrays are not modified during optimization.

Input dimensions must match the problem definition. Invalid dimensions
must be reported rather than silently reshaped or truncated.

NumPy will be a runtime dependency of the Python package. See
[Building Invergent](build.md#distribution-strategy-planned) for the
planned installation and dependency configuration.

## Forward Models and Differentiation

Python forward models are callables that receive parameter arrays and
return predicted values.

Each callable receives its parameter blocks in registration order.
Returned values must match the corresponding target dimension.

Python-defined models use numerical differentiation in the initial
implementation. The native C++ automatic differentiation interface
cannot be directly applied to arbitrary Python callables.

The native C++ API supports analytical differentiation. A Python
callback contract for user-defined Jacobians must be defined before
exposing this capability.

## Objective Configuration

The Python interface will expose native observation weights, robust loss functions, and regularization through ModelOptions and Problem.add_regularization().

Objective contributions, raw observation residuals, and target acceptance follow the C++ API contract.

Nonlinear equality and inequality constraints are also planned for the Python interface. They use the native constraint contract and remain separate from the objective. Python callback and algorithm-enum bindings will be defined during binding implementation.

## Solver Configuration

The Python interface preserves the native solver options:

- `backend`
- `linear_solver`
- `max_iterations`
- `num_threads`
- `function_tolerance`
- `parameter_tolerance`
- `gradient_tolerance`
- `target_tolerances`
- `nlopt`
- `analysis`

Unspecified options retain their native defaults, subject to the C++ validation contract. NLopt selection is explicit and requires an applicable stopping criterion when free coordinates exist. The native Ceres-specific options are not interchangeable with NLopt stopping settings.

CPU is the default execution backend. CUDA must be explicitly requested and follows the native execution contract defined in [cuda.md](cuda.md). NLopt operates on the CPU only.

## Result Contract

The Python result exposes:

- `requested_backend`
- `requested_linear_solver`
- `linear_solver_used`
- `linear_algebra_library`
- `num_linear_solves`
- `num_iterations`
- `total_solver_time`
- `linear_solver_time`
- `residual_evaluation_time`
- `jacobian_evaluation_time`
- `parameters`
- `parameter_offsets`
- `predicted`
- `residuals`
- `final_cost`
- `target_met`
- `converged`
- `solution_usable`
- `termination`
- `message`
- `evaluation_message`
- `requested_nlopt_algorithm`
- `nlopt_result_code`
- `num_objective_evaluations`
- `constraint_values`
- `constraints_met`
- `analysis`
- `analysis_message`
- `parameter_block(id)`

Result values and termination semantics remain consistent with the
C++ API.

Solver convergence does not imply exact target recovery.

The planned bindings will expose the native analysis options, sparse Jacobian representation, free-parameter indices, optional diagnostics, and uncertainty results without recomputing them in Python. The concrete Python array and sparse-matrix representation will be defined during binding implementation.

## Memory Ownership and Threading

The binding retains Python model callables for the lifetime of their
registered models.

Result arrays and callback arguments must remain valid for their
Python-visible lifetime without referencing expired solver memory.

The Global Interpreter Lock (GIL) is released during native optimization
and acquired whenever Python callbacks or Python objects are accessed.

The problem must not be modified while a solve is in progress.

## Error Handling

Native C++ exceptions are translated into appropriate Python exceptions.

Exceptions raised by Python model callbacks must propagate to the caller
without losing their original exception type or traceback.

Numerical termination and unsuccessful target recovery retain their
native result semantics.

## Validation

Python bindings must be tested for:

- Package installation and import.
- Direct and structured problem solving.
- Shared parameter blocks, bounds, and fixed parameters.
- NLopt optimization and nonlinear constraint callbacks, including result diagnostics.
- Numerical differentiation.
- Numerical consistency with equivalent C++ problems, including optional analysis results and unavailable uncertainty diagnostics.
- Invalid inputs and callback outputs.
- Exception propagation.
- Array ownership and object lifetime.
- Multithreaded callback execution.
- CPU and CUDA execution when supported.