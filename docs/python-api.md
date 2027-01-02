# Python API

## Overview

Invergent exposes its native C++ implementation to Python through
pybind11 and NumPy. Problem validation, numerical differentiation,
optimization, and result evaluation remain in the C++ implementation.
The bindings follow the numerical contract in [cpp-api.md](cpp-api.md).
See [Building Invergent](build.md#python-bindings) for source-build
instructions and [wheel installation](build.md#python-wheel-installation).
Version 0.1.0 is available from PyPI as `invergent` (CPU) and
`invergent-cu13` (CUDA). Install only one distribution per environment.

## Public Interface

The Python extension exposes the following objects.

| Object | Description |
| --- | --- |
| `Backend` | CPU and CUDA execution backend selection. |
| `CudaStatus` | CUDA build support and runtime availability. |
| `cuda_status` | Queries native CUDA availability. |
| `Parameters` | Initial values, bounds, and fixed parameter indices. |
| `Problem` | Parameter blocks, forward models, target values, and nonlinear constraints. |
| `LinearSolver` | Linear solver selection. |
| `SolverOptions` | Solver configuration and acceptance tolerances. |
| `NloptAlgorithm`, `NloptOptions` | Native NLopt algorithm selection and stopping options. |
| `Result` | Estimated parameters and solver diagnostics. |
| `solve` | Solves a direct or structured inverse problem. |
| `Loss` | Robust loss selection. |
| `RobustLoss` | Robust loss configuration. |
| `ModelOptions` | Model weights and loss configuration. |
| `RankMethod`, `AnalysisOptions`, `UncertaintyOptions` | Native post-solve analysis configuration. |
| `SparseJacobian`, `AnalysisResult`, `UncertaintyResult` | Native analysis results. |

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
Use `Parameters(initial, lower=(), upper=(), fixed_indices=[])` for
parameter definitions. Empty bound arrays represent unbounded sides.
The initial values remain unchanged by the solver.

## Data Representation

- Real numeric vectors accept Python sequences and one-dimensional NumPy
  arrays, including non-contiguous arrays. Boolean, integer, unsigned
  integer, and floating-point arrays are converted to double precision.
- Complex, object, and other non-real numeric dtypes are rejected.
- Parameter and component indices are zero-based integers.
- Numeric array properties return independent NumPy copies. Changing a
  returned array does not modify the underlying C++ object.
- Unavailable optional result values are represented by `None`.
- Input arrays are not modified during optimization.

Input dimensions must match the problem definition. Invalid dimensions
are reported rather than silently reshaped or truncated. Vector-valued
models return one-dimensional arrays or sequences, even for a single
output.

NumPy is a Python runtime dependency. SciPy and pytest are development
dependencies used by the tests, not by the binding implementation.

## Forward Models and Differentiation

Python forward models are callables that receive parameter arrays and
return predicted values.

Each callable receives its parameter blocks in the order specified by
its `parameters` argument. Returned values must match the corresponding
target dimension. Callbacks receive independent read-only NumPy arrays.

When `jacobian` is omitted or `None`, the native solver uses numerical
differentiation. Supplying a Jacobian callback selects analytical
differentiation. C++ automatic differentiation is not available for
Python-defined callbacks.

For the direct interface, the Jacobian callback returns a two-dimensional
matrix with shape `(output_count, parameter_count)`.

```python
result = inv.solve(
    model=lambda x: [x[0] ** 2],
    target=[25.0],
    parameters=inv.Parameters(initial=[2.0]),
    jacobian=lambda x: [[2.0 * x[0]]],
)
```

For structured models, regularizers, and constraints, the Jacobian
callback returns a sequence containing one two-dimensional matrix per
associated parameter block, in the same order as the model arguments.
Each matrix contains derivatives of the raw model output with respect
to all coordinates of its block, including fixed coordinates. The
native implementation handles weighting and free-coordinate mapping.

```python
problem = inv.Problem()
a = problem.add_parameters(inv.Parameters(initial=[1.0]))
b = problem.add_parameters(inv.Parameters(initial=[4.0]))

problem.add_model(
    parameters=[a, b],
    target=[5.0, 6.0],
    model=lambda x, y: [x[0] + y[0], x[0] * y[0]],
    jacobian=lambda x, y: [
        [[1.0], [y[0]]],
        [[1.0], [x[0]]],
    ],
)

result = inv.solve(problem)
```

## Objective Configuration

`ModelOptions(weights=(), loss=None)` configures observation or
regularization weights and robust loss. The direct interface accepts
`model_options`; `Problem.add_model()` and `Problem.add_regularization()`
accept `options`. Robust loss is configured with `RobustLoss(type, scale)`
and the `Loss` enum. It applies to a residual block, not individually to
each observation within the block.

Regularization uses `Problem.add_regularization(parameters, reference,
model, options=..., jacobian=None)`. Objective contributions, raw
observation residuals, and target acceptance follow the C++ API contract.

`Problem.add_equality_constraint(parameters, tolerances, model,
jacobian=None)` and `Problem.add_inequality_constraint(parameters,
tolerances, model, jacobian=None)` register nonlinear constraints. Their
callbacks return raw constraint values, with equality requiring zero and
inequality requiring non-positive values, within the specified tolerances.
Nonlinear constraints require an applicable NLopt algorithm and remain
separate from the objective.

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

`NloptOptions(algorithm)` requires a member of `NloptAlgorithm`, such as
`LD_SLSQP` or `LN_NELDERMEAD`. Its configurable properties include
`algorithm`, `max_evaluations`, `max_time`, `stop_value`, `ftol_rel`,
`ftol_abs`, `xtol_rel`, `xtol_abs`, `population`, and `local_algorithm`.

```python
options = inv.SolverOptions()
nlopt = inv.NloptOptions(inv.NloptAlgorithm.LD_SLSQP)
nlopt.max_evaluations = 1000
nlopt.xtol_abs = 1e-10
options.nlopt = nlopt
```

Use `inv.cuda_status().available()` to check native CUDA availability.
`Backend.CUDA` requires a CUDA-enabled build and a usable CUDA device.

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

## Post-solve Analysis

Analysis is disabled by default. To request analysis and local uncertainty
estimation, configure the options before solving:

```python
options = inv.SolverOptions()
analysis = inv.AnalysisOptions()
analysis.rank_method = inv.RankMethod.DenseSVD
analysis.compute_null_space = True
analysis.uncertainty = inv.UncertaintyOptions()
options.analysis = analysis

result = inv.solve(
    model=lambda x: [x[0], x[0], x[0]],
    target=[1.0, 2.0, 3.0],
    parameters=inv.Parameters(initial=[1.0]),
    options=options,
)
```

`AnalysisOptions` also exposes `relative_rank_threshold` (DenseSVD only)
and `sparse_pivot_threshold` (SparseQR only). An unset `noise_variance`
in `UncertaintyOptions` requests estimation from weighted residuals.

`Result.analysis` is `None` when unavailable or not requested. The
`AnalysisResult` exposes raw and weighted Jacobians, raw and weighted
sensitivity, free parameter indices, rank, nullity, singular values,
condition number, null space, uncertainty, and diagnostic messages.
Singular values, condition number, and orthonormal null-space basis are
specific to DenseSVD. SparseQR reports rank and nullity; requesting a
null-space basis with SparseQR is invalid.

Each `SparseJacobian` exposes `rows`, `columns`, `row_offsets`,
`column_indices`, and `values` in compressed sparse row (CSR) format.
A SciPy sparse matrix can be constructed separately if needed:

```python
from scipy.sparse import csr_matrix

j = result.analysis.weighted_jacobian
matrix = csr_matrix(
    (j.values, j.column_indices, j.row_offsets),
    shape=(j.rows, j.columns),
)
```

When available, `UncertaintyResult` exposes `noise_variance`,
`degrees_of_freedom`, `covariance`, `variances`, `standard_errors`, and
`correlation`. Covariance and correlation are two-dimensional NumPy
arrays in free-parameter order. The null-space basis has shape
`(free_parameter_count, nullity)`. Optional values are `None` when
unavailable; consult the analysis messages and the numerical conditions
in the [C++ API](cpp-api.md#parameter-analysis).

## Memory Ownership and Threading

The binding retains Python model callables for the lifetime of their
registered models.

Result arrays and callback arguments are independent copies and remain
valid for their Python-visible lifetime without referencing expired
solver memory. `Result.parameter_block(id)` returns a copy, not a view.

The native problem and solver options are copied before optimization.
The Global Interpreter Lock (GIL) is released during the native solve
and acquired for Python callback evaluation. Callbacks remain shared
Python objects; the caller is responsible for their own mutable state.

## Error Handling

Native C++ exceptions are translated into appropriate Python exceptions.
Invalid argument values raise `ValueError`, unsupported numeric dtypes
raise `TypeError`, and invalid result block indices raise `IndexError`. Requesting CUDA in a CPU-only build raises
`ValueError`; a missing CUDA device in a CUDA-enabled build is reported
as a runtime error.

Exceptions raised by Python model callbacks propagate to the caller
without losing their original exception type or traceback.

Numerical termination and unsuccessful target recovery retain their
native result semantics.

## Validation

Source-build Python bindings are validated with pytest. Coverage includes:

- Import from the built extension.
- Direct and structured problem solving.
- Shared parameter blocks, bounds, and fixed parameters.
- NLopt optimization and nonlinear constraint callbacks, including result diagnostics.
- Numerical and analytical differentiation.
- Numerical consistency with equivalent C++ problems, including optional analysis results and unavailable uncertainty diagnostics.
- Invalid inputs and callback outputs.
- Exception propagation.
- Array ownership and object lifetime.
- Multithreaded callback execution.
- CPU and CUDA execution in the applicable builds.

Installed CPU and CUDA wheel validation and installation from PyPI are
recorded in [Testing and Validation](testing.md).