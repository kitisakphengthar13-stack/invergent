# Python API

## Overview

Invergent estimates unknown parameters using Python forward models and NumPy arrays. Install `invergent` for CPU or `invergent-cu13` for CUDA from [PyPI](build.md#python-installation). Both expose `import invergent`. Install only one distribution per environment. The numerical and result contracts are described below.

## Quick Start

```python
import invergent as inv
import numpy as np

t = np.array([0., 1., 2., 3.])
observed = np.array([1.1, 2.9, 5.1, 6.9])

result = inv.solve(
    model=lambda p: p[0] * t + p[1],
    target=observed,
    parameters=inv.Parameters(initial=[1., 0.]),
)

if not result.solution_usable:
    raise RuntimeError(result.message)

print("Parameters:", result.parameters)  # Approximately [1.96, 1.06]
print("Predictions:", result.predicted)
print("Residuals:", result.residuals)
```

The model returns predictions for the observed data. Invergent minimizes the
difference between predictions and observations. The caller supplies both the
model and initial parameter estimates. The returned parameter array contains the
estimate; check `solution_usable` and any relevant acceptance diagnostics before using it.

### Plot Results

Result vectors are NumPy arrays. With the optional matplotlib library installed,
the same result can be plotted directly:

```python
import matplotlib.pyplot as plt

fig, (fit, residual) = plt.subplots(2, 1, sharex=True)
fit.scatter(t, observed, label="Observed")
fit.plot(t, result.predicted, label="Fitted")
fit.legend()
residual.axhline(0, color="black")
residual.scatter(t, result.residuals)
residual.set_xlabel("t")
residual.set_ylabel("Residual")
plt.show()
```

matplotlib is optional and is not installed by Invergent.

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

A single forward model can be solved without explicitly constructing a `Problem`.

`solve(model, target, parameters, options=SolverOptions(), model_options=ModelOptions(), jacobian=None) -> Result`

The displayed defaults describe the values supplied when arguments are omitted. The model is a callable, target is a finite one-dimensional numeric vector, and parameters is a `Parameters` object. `options` and `model_options` specify the solver and objective configuration. `jacobian` is an optional callable returning the analytical derivative matrix.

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

The structured interface supports multiple parameter blocks, multiple forward models, and shared parameters.

`solve(problem, options=SolverOptions()) -> Result`

`Problem()` creates an empty problem. `add_parameters(parameters) -> int` returns a zero-based block identifier. `add_model(parameters, target, model, options=ModelOptions(), jacobian=None) -> None` registers an observation model. The `parameters` argument is a sequence of block identifiers, in callback argument order.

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

Use `Parameters(initial, lower=(), upper=(), fixed_indices=[])` for parameter definitions. The fields are writable. Initial values must be finite and non-empty. Bounds must be empty or match the initial dimension; individual infinities represent unbounded coordinates. Initial values must satisfy the bounds. Equal finite lower and upper bounds fix a coordinate. Fixed indices are zero-based and retain their initial values.

Target vectors determine output sizes and must be finite and non-empty.
Model parameter identifiers must exist, and a model must reference at least
one block without duplicate identifiers. At least one observation model is
required. Initial parameter values are not modified by solving.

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

NumPy is a runtime dependency installed with Invergent. SciPy and matplotlib can be installed separately when needed for data analysis or visualization.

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

### Bounded and Robust Fitting

```python
import invergent as inv
import numpy as np

t = np.arange(5, dtype=float)
observed = np.array([1.0, 3.0, 5.0, 7.0, 30.0])

problem = inv.Problem()
p = problem.add_parameters(inv.Parameters(
    initial=[1.0, 0.0], lower=[0.0, -10.0], upper=[10.0, 10.0]
))

for x, y in zip(t, observed):
    problem.add_model(
        parameters=[p],
        target=[y],
        model=lambda a, x=x: [a[0] * x + a[1]],
        options=inv.ModelOptions(
            weights=[1.0],
            loss=inv.RobustLoss(inv.Loss.Huber, 1.0),
        ),
    )

result = inv.solve(problem)
print(result.parameters)
```

Weights must be finite and non-negative; omitted weights are one. Zero-weight
observations remain in the results but do not contribute to the objective.
Supported losses are `Huber`, `SoftL1`, `Cauchy` and `Tukey`. The scale
must be finite and positive. Separate observation blocks are used above
because robust loss applies to the entire weighted residual block.

### Regularization

```python
import invergent as inv

problem = inv.Problem()
p = problem.add_parameters(inv.Parameters(initial=[0.0]))
problem.add_model([p], [10.0], lambda x: [x[0]])
problem.add_regularization(
    [p], [0.0], lambda x: [x[0]],
    options=inv.ModelOptions(weights=[1.0]),
)

result = inv.solve(problem)
print(result.parameters)  # Approximately [5.]
print(result.predicted)   # Approximately [5.], not the regularizer
```

Regularization contributes to the objective, not to observation predictions,
raw residuals or target acceptance.

### Nonlinear Constraints

```python
import invergent as inv

problem = inv.Problem()
p = problem.add_parameters(inv.Parameters(initial=[1.0], lower=[0.0], upper=[10.0]))
problem.add_model([p], [5.0], lambda x: [x[0]])
problem.add_inequality_constraint(
    [p], [1e-8], lambda x: [x[0] ** 2 - 9.0]
)

options = inv.SolverOptions()
nlopt = inv.NloptOptions(inv.NloptAlgorithm.LD_SLSQP)
nlopt.max_evaluations = 1000
nlopt.xtol_rel = 1e-8
options.nlopt = nlopt

result = inv.solve(problem, options)
print(result.parameters)     # Approximately [3.]
print(result.constraints_met)  # True
```

Constraint tolerances must be finite, non-negative and non-empty. They
determine the constraint output dimensions. Equality callbacks return
values that must be zero; inequality callbacks return signed values that
must be non-positive. Do not square constraint violations.

## Solver Configuration

Create `SolverOptions()` and set only the desired properties.

| Property | Default | Meaning |
| --- | --- | --- |
| `backend` | `Backend.CPU` | CPU or CUDA execution |
| `linear_solver` | `LinearSolver.DenseQR` | DenseQR or SparseNormalCholesky |
| `max_iterations` | None | Native Ceres iteration limit |
| `num_threads` | None | Native Ceres evaluation thread count |
| `function_tolerance` | None | Ceres objective convergence tolerance |
| `parameter_tolerance` | None | Ceres parameter convergence tolerance |
| `gradient_tolerance` | None | Ceres gradient convergence tolerance |
| `target_tolerances` | Empty | Absolute per-observation acceptance tolerances |
| `nlopt` | None | Explicit complementary NLopt optimizer |
| `analysis` | None | Optional post-solve numerical analysis |

Target tolerances must match the total observation output dimension if supplied.
They apply to unweighted observation residuals; an empty vector disables target
acceptance. Native solver convergence is independent of target satisfaction.

When using NLopt, leave the Ceres-specific iteration and convergence tolerances
unset and the linear solver at DenseQR (not used by NLopt). NLopt requires at
least one enabled stopping criterion for problems with free coordinates: a
positive evaluation/time limit, objective threshold or tolerance. A non-positive
stop_value is forwarded when another criterion is enabled. Use an algorithm
compatible with the problem's bounds and constraints.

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

The returned `Result` contains the estimated parameters and diagnostics.
Optional fields are `None` when unavailable.

| Property | Meaning |
| --- | --- |
| `parameters` | Flattened estimated parameter coordinates |
| `parameter_offsets` | Boundaries of registered parameter blocks |
| `parameter_block(id)` | Copy of the referenced parameter block |
| `predicted` | Final observation outputs, in registration order |
| `residuals` | Raw observation errors (prediction minus target) |
| `final_cost` | Objective including weighting, robust loss and regularization |
| `target_met` | All specified target tolerances satisfied |
| `converged` | Optimizer-specific convergence status |
| `solution_usable` | Optimizer-specific usability status |
| `termination` | Native termination reason |
| `message` | Solver diagnostic |
| `evaluation_message` | Model or constraint evaluation diagnostic |
| `requested_backend` | Requested execution backend |
| `requested_linear_solver` | Requested Ceres linear solver |
| `linear_solver_used` | Recorded native linear solver |
| `linear_algebra_library` | Recorded Ceres linear algebra library |
| `num_linear_solves` | Native linear solver call count |
| `num_iterations` | Last recorded Ceres minimizer iteration |
| `total_solver_time` | Native solve/optimization time in seconds |
| `linear_solver_time` | Native linear solver time in seconds |
| `residual_evaluation_time` | Residual-only evaluation time in seconds |
| `jacobian_evaluation_time` | Residual and Jacobian evaluation time in seconds |
| `requested_nlopt_algorithm` | Selected native NLopt algorithm name |
| `nlopt_result_code` | Native NLopt termination code |
| `num_objective_evaluations` | NLopt objective evaluation count |
| `constraint_values` | Signed final nonlinear constraint outputs |
| `constraints_met` | Nonlinear constraint feasibility |
| `analysis` | Optional numerical analysis result |
| `analysis_message` | Analysis evaluation or storage diagnostic |

Check `solution_usable` before treating the parameters as a verified estimate.
Convergence does not imply target satisfaction, uniqueness, or global optimality;
a usable result may exist without convergence. `target_met` is None when
acceptance is disabled or unavailable. Predictions and residuals are None if
final model evaluation fails. Ceres-specific timing and linear solver fields
are not reported by NLopt. Native solver time does not include the entire solve.

See the [numerical result semantics](cpp-api.md#solution-status) for detailed
native termination behavior shared by both languages.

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
unavailable; consult the analysis messages. Covariance requires free coordinates, full column rank, reported convergence and no robust loss, regularization, nonlinear constraints or active bounds on free coordinates. Estimating noise variance also requires positive residual degrees of freedom. Uncertainty follows a local linearized model, not a guarantee of parameter recovery. See [Uncertainty Estimation](cpp-api.md#uncertainty-estimation) for the statistical assumptions and equations.

## Memory Ownership and Threading

The binding retains Python model callables for the lifetime of their
registered models.

Result arrays and callback arguments are independent copies and remain
valid for their Python-visible lifetime without referencing expired
solver memory. `Result.parameter_block(id)` returns a copy, not a view.

The registered problem and solver options are not modified by solving. The GIL is released during the native solve and acquired when invoking Python callbacks. Callbacks may share mutable state; ensure it is safe for the selected thread configuration.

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

See [Validation and Benchmarks](testing.md) for the tested release configurations and numerical coverage.
