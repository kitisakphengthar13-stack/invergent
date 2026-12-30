# C++ API

## Overview

The C++ API provides interfaces for defining inverse problems,
configuring numerical optimization, and retrieving results.

All public interfaces are available through:

```cpp
#include <invergent/invergent.hpp>
```

Public symbols belong to the `invergent` namespace. Symbols in
`invergent::detail` are internal implementation details.

This document describes the native C++ API for CPU and CUDA execution.

## Public Interface

| Symbol | Type | Responsibility |
| --- | --- | --- |
| `Backend` | Enum | Execution backend selection |
| `CudaStatus` | Struct | CUDA build support and runtime availability |
| `cuda_status()` | Function | Queries CUDA runtime device availability |
| `ParameterId` | Type alias | Parameter block identifier |
| `Parameters` | Struct | Parameter values and constraints |
| `Problem` | Class | Inverse problem definition |
| `Diff` | Enum | Differentiation method |
| `LinearSolver` | Enum | Linear solver selection |
| `SolverOptions` | Struct | Solver configuration |
| `NloptOptions` | Struct | Native NLopt algorithm and stopping options |
| `Result` | Struct | Estimated values and diagnostics |
| `solve()` | Function | Numerical optimization |
| `Loss` | Enum | Robust loss selection |
| `RobustLoss` | Struct | Robust loss configuration |
| `ModelOptions` | Struct | Observation weights and loss configuration |

## Parameters

```cpp
struct Parameters {
    std::vector<double> initial;
    std::vector<double> lower;
    std::vector<double> upper;
    std::vector<std::size_t> fixed_indices;
};
```

- Initial values must be finite and non-empty.
- Bounds must be empty or match the initial parameter dimension.
- Empty lower and upper bounds represent unbounded directions.
- Individual bounds may use negative or positive infinity
  to represent unbounded directions.
- Initial values must satisfy all specified bounds.
- Equal finite lower and upper bounds fix the corresponding
  parameter.
- Fixed indices are zero-based and must be valid.
- Fixed parameters retain their initial values.
- Solving a problem does not modify its registered initial values.

Parameter block dimensions must be representable by the
numerical backend.

## Problem

```cpp
using ParameterId = std::size_t;

class Problem {
public:
    ParameterId add_parameters(Parameters parameters);

    template<Diff Method = Diff::Automatic, typename Model>
    void add_model(
        std::vector<ParameterId> parameters,
        std::vector<double> target,
        Model&& model,
        ModelOptions options = {}
    );

    template<Diff Method = Diff::Automatic, typename Model>
    void add_regularization(
        std::vector<ParameterId> parameters,
        std::vector<double> reference,
        Model&& model,
        ModelOptions options = {}
    );

    template<Diff Method = Diff::Automatic, typename Model>
    void add_equality_constraint(
        std::vector<ParameterId> parameters,
        std::vector<double> tolerances,
        Model&& model
    );

    template<Diff Method = Diff::Automatic, typename Model>
    void add_inequality_constraint(
        std::vector<ParameterId> parameters,
        std::vector<double> tolerances,
        Model&& model
    );
};
```

A Problem owns parameter definitions, observation models, regularization models, nonlinear constraints, and their configurations.

### Parameter Registration

`add_parameters()` registers a parameter block and returns
its identifier. Identifiers are zero-based and assigned in
registration order.

Parameter blocks that are not referenced by any observation or regularization model do not contribute to the objective, but may be referenced by nonlinear constraints.

### Model Registration

`add_model()` associates a forward model with parameter blocks
and target observations.

- Parameter identifiers must reference registered blocks.
- Each model must reference at least one parameter block.
- Duplicate parameter identifiers within a single model
  are not permitted.
- Target observations must be finite and non-empty.
- The number of target values determines the model output size.

Parameter blocks that are not referenced by any observation or regularization model do not contribute to the objective.

### Nonlinear Constraints

`add_equality_constraint()` registers a vector-valued function $h(x)=0$. `add_inequality_constraint()` registers a vector-valued function $g(x)\leq 0$. The tolerance vector determines the output dimension and must be non-empty, finite, and non-negative. Parameter block registration and differentiation follow the structured model contract.

The callback must return signed constraint values relative to zero, not squared violations or penalties. A constraint is satisfied at the returned parameters when each equality component satisfies $|h_i(x)|\leq \epsilon_i$ and each inequality component satisfies $g_i(x)\leq \epsilon_i$. Tolerances are passed to NLopt for its stopping tests and used for the final feasibility check; they do not shift the mathematical constraint.

Constraints require explicit NLopt selection. They are not part of the least-squares objective and do not appear in observation predictions, residuals, or target tolerances.

## Model Contract

A forward model computes predicted observations from parameters.
Invergent constructs residuals by subtracting target observations
from model outputs.

The following callback examples apply to automatic and numerical
differentiation. Analytical callbacks are described in the
Differentiation section.

### Direct Model

```cpp
auto model = [](auto parameters, auto output) -> bool {
    output[0] = parameters[0] * parameters[0];
    return true;
};
```

The model receives a read-only parameter span and a writable
output span.

### Structured Model

```cpp
auto model = [](auto const* const* parameters,
                auto output) -> bool {
    output[0] = parameters[0][0] + parameters[1][0];
    return true;
};
```

Parameter blocks are provided in the order specified during
model registration.

### Evaluation Requirements

- The model must be callable through a const reference.
- Parameter inputs must not be modified.
- Every output component must be written.
- Successful evaluations must produce finite values.
- Returning `false` indicates an unsuccessful evaluation.
- Exceptions raised by the model are propagated to the caller.
- Evaluation pointers and spans must not be retained.
- Repeated evaluations at identical parameters should produce
  consistent results.

In Ceres, an unsuccessful evaluation does not necessarily terminate the entire optimization process. In NLopt, a failed objective or constraint evaluation requests a forced stop. Original callback exceptions are rethrown.

## Objective Configuration

```cpp
enum class Loss {
    Huber,
    SoftL1,
    Cauchy,
    Tukey
};

struct RobustLoss {
    Loss type;
    double scale;
};

struct ModelOptions {
    std::vector<double> weights;
    std::optional<RobustLoss> loss;
};
```

### Weighted Observations

Weights define the contribution of individual residual components to the objective.

- Empty weights represent unit weights.
- Non-empty weights must match the output dimension.
- Weights must be finite and non-negative.
- Zero weights remove the corresponding residual contribution from the objective without removing observations from the result.

Residuals supplied to the numerical backend are scaled by the square root of their respective weights.

### Robust Loss

An unset loss uses ordinary squared loss.

Supported robust loss functions are Huber, Soft L1, Cauchy, and Tukey. Their implementations are provided by Ceres.

The scale must be finite, positive, and numerically representable by the selected native loss implementation.

The loss is applied to the squared norm of the entire weighted residual block. Independent robustification requires separate model blocks.

### Regularization

`add_regularization()` registers a model with reference values using the same differentiation, weighting, and loss configuration as observation models.

Regularization contributes to the optimization objective but is excluded from observation predictions, residuals, and target acceptance.

At least one observation model is required.

### Objective Function

The objective combines observation and regularization contributions:

$$
C(x) =
\frac{1}{2}\sum_i \rho_i(\|W_i^{1/2}r_i(x)\|_2^2)
+
\frac{1}{2}\sum_j \psi_j(\|V_j^{1/2}(G_j(x)-b_j)\|_2^2)
$$

Weights represent diagonal weighting matrices. Full covariance weighting is not provided directly by `ModelOptions`.

Ceres minimizes the least-squares formulation directly. NLopt uses the same scalar objective and, when requested, its gradient evaluated by Ceres. Nonlinear constraints are not included in this objective.

## Differentiation

```cpp
enum class Diff {
    Automatic,
    Numeric,
    Analytical
};
```

| Method | Requirement |
| --- | --- |
| `Automatic` | Model supports `double` and Ceres automatic differentiation scalar types |
| `Numeric` | Model supports evaluation using `double` |
| `Analytical` | Model provides outputs and analytical Jacobians |

Automatic differentiation is the default.

### Numerical Differentiation

Numerical differentiation uses central finite differences with native Ceres settings.

Numerical differentiation may evaluate models at perturbed parameter values outside the specified bounds. Components that are fixed within a partially variable parameter block may also be perturbed during derivative evaluation.

Model validity must therefore account for the selected differentiation method.

### Analytical Differentiation

Select `Diff::Analytical` when registering a model or calling the direct solve interface. The model provides raw outputs and their derivatives through the same callback.

The direct callback receives:

```cpp
bool model(
    std::span<const double> parameters,
    std::span<double> output,
    std::span<double> jacobian
);
```

The structured callback receives:

```cpp
bool model(
    const double* const* parameters,
    std::span<double> output,
    std::span<const std::span<double>> jacobians
);
```

Each Jacobian block is stored in row-major order. For m outputs and a parameter block of n values, the block contains m * n elements. Element `row * n + col` is the derivative of output `row` with respect to parameter `col` in that block.

- An empty Jacobian span indicates that derivatives are not requested.
- In structured models, non-empty outer spans contain one Jacobian span per parameter block in the order specified during model registration. Individual spans may be empty.
- Requested Jacobian blocks describe derivatives with respect to the full parameter block, including fixed coordinates within a partially variable block.
- Every output and requested Jacobian element must be written and finite.
- The callback must not retain evaluation spans or pointers.

The library applies observation weights to residuals and Jacobians. Ceres handles robust loss and the objective's fixed parameter manifolds. For NLopt, requested constraint Jacobians are mapped from the full parameter blocks to the free coordinates.

Analytical differentiation is supported by observation and regularization models on both execution backends and by nonlinear constraints with NLopt. Derivative-free algorithms do not request Jacobians.

The mathematical correctness of user-defined derivatives remains the caller's responsibility.

## Solver Configuration

```cpp
enum class Backend {
    CPU,
    CUDA
};

enum class LinearSolver {
    DenseQR,
    SparseNormalCholesky
};

struct NloptOptions {
    explicit NloptOptions(nlopt::algorithm method);

    nlopt::algorithm algorithm;

    std::optional<int> max_evaluations;
    std::optional<double> max_time;
    std::optional<double> stop_value;
    std::optional<double> ftol_rel;
    std::optional<double> ftol_abs;
    std::optional<double> xtol_rel;
    std::optional<double> xtol_abs;
    std::optional<unsigned> population;
    std::optional<nlopt::algorithm> local_algorithm;
};

struct SolverOptions {
    LinearSolver linear_solver = LinearSolver::DenseQR;

    std::optional<int> max_iterations;
    std::optional<int> num_threads;

    std::optional<double> function_tolerance;
    std::optional<double> parameter_tolerance;
    std::optional<double> gradient_tolerance;

    std::vector<double> target_tolerances;

    Backend backend = Backend::CPU;
    std::optional<NloptOptions> nlopt;
};
```

When `nlopt` is unset, Ceres remains the default optimizer.

### Linear Solvers

| Solver | CPU implementation | CUDA implementation |
| --- | --- | --- |
| `DenseQR` | Eigen | CUDA |
| `SparseNormalCholesky` | Eigen Sparse | cuDSS |

CPU and DenseQR are the default configuration.

Unspecified optional settings retain their native solver defaults.

### NLopt Optimization

Set `SolverOptions::nlopt` to explicitly select a native NLopt algorithm:

```cpp
invergent::SolverOptions options;
options.nlopt.emplace(nlopt::LD_SLSQP);
options.nlopt->max_evaluations = 1000;
options.nlopt->xtol_rel = 1e-8;
```

The native `nlopt::algorithm` enum is available through the public C++ header. Algorithm support, bounds, and nonlinear constraint requirements depend on the installed NLopt implementation. For example, COBYLA supports derivative-free constrained local search, SLSQP supports gradient-based constrained local search, and DIRECT-L requires a finite search domain for global search. No automatic algorithm selection or CUDA fallback is provided.

| NLopt option | Meaning |
| --- | --- |
| `max_evaluations` | Native objective evaluation limit |
| `max_time` | Native optimization time limit in seconds |
| `stop_value` | Objective threshold for early termination |
| `ftol_rel`, `ftol_abs` | Relative and absolute objective tolerances |
| `xtol_rel`, `xtol_abs` | Relative and uniform absolute parameter tolerances |
| `population` | Native population configuration, where applicable |
| `local_algorithm` | Explicit subsidiary optimizer selection, where applicable |

Options are forwarded to NLopt, except that supplied floating-point stopping options must be finite. When free coordinates exist, at least one stopping criterion must be explicitly enabled (a positive evaluation/time limit, objective threshold, or tolerance). An objective threshold of zero alone does not enable a stopping criterion in Invergent. The subsidiary optimizer, when specified, receives the same stopping configuration.

NLopt runs only with `Backend::CPU`, including in CUDA-enabled builds. Ceres-specific iteration and convergence tolerances must remain unset, and `linear_solver` must remain its default value (`DenseQR`), which is not used by NLopt. `num_threads` controls Ceres objective evaluation, not NLopt's optimization algorithm. `target_tolerances` retain their original observation acceptance semantics.

Only free coordinates are passed to NLopt. Returned parameters retain all registered blocks and fixed coordinates. If all coordinates are fixed, the objective and constraints are evaluated without invoking NLopt, and its native termination code and evaluation count remain unset.

### CUDA Availability

```cpp
struct CudaStatus {
    bool build_enabled = false;
    std::optional<int> device_count;
    std::string error;

    bool available() const noexcept;
};

CudaStatus cuda_status();
```

`build_enabled` indicates whether Invergent was built with CUDA support.

`device_count` reports the number of visible CUDA devices when enumeration succeeds. It remains unset when enumeration is unavailable or fails.

`error` describes unavailable CUDA support or runtime failures.

`available()` indicates that CUDA support is enabled and at least one CUDA device is visible. It does not guarantee successful GPU computation.

### Target Tolerances

Target tolerances define absolute acceptance thresholds for
individual model outputs.

- An empty tolerance vector disables target acceptance evaluation.
- A non-empty vector must match the total number of observation outputs.
- Tolerances must be finite and non-negative.
- Tolerances follow observation model registration and output ordering.

A target is satisfied when every residual meets:

$$
|r_i| \leq \epsilon_i
$$

Target acceptance uses raw observation residuals independently of weights, robust loss functions, and regularization.

## Solve Interface

### Direct Interface

```cpp
template<Diff Method = Diff::Automatic, typename Model>
Result solve(
    Model&& model,
    std::vector<double> target,
    Parameters parameters,
    const SolverOptions& options = {},
    ModelOptions model_options = {}
);
```

The direct interface constructs a problem containing one
parameter block and one forward model.

### Structured Interface

```cpp
Result solve(
    const Problem& problem,
    const SolverOptions& options = {}
);
```

The structured interface solves a registered problem containing
one or more models and parameter blocks. Nonlinear constraints can be registered through this interface.

Both interfaces use the same numerical solver dispatch.

Optimization operates on separate working parameter storage.
The registered problem definition remains unchanged.

## Result

```cpp
struct Result {
    std::vector<double> parameters;
    std::vector<std::size_t> parameter_offsets;

    std::optional<std::vector<double>> predicted;
    std::optional<std::vector<double>> residuals;
    std::optional<double> final_cost;
    std::optional<bool> target_met;

    bool converged = false;
    bool solution_usable = false;

    std::string termination;
    std::string message;
    std::string evaluation_message;

    std::optional<std::string> requested_nlopt_algorithm;
    std::optional<int> nlopt_result_code;
    std::optional<int> num_objective_evaluations;
    std::optional<std::vector<double>> constraint_values;
    std::optional<bool> constraints_met;

    std::optional<Backend> requested_backend;
    std::optional<LinearSolver> requested_linear_solver;

    std::optional<std::string> linear_solver_used;
    std::optional<std::string> linear_algebra_library;

    std::optional<int> num_linear_solves;

    std::optional<double> total_solver_time;
    std::optional<double> linear_solver_time;
    std::optional<double> residual_evaluation_time;
    std::optional<double> jacobian_evaluation_time;

    std::optional<int> num_iterations;

    std::span<const double>
    parameter_block(std::size_t id) const;
};
```

### Numerical Results

| Member | Meaning |
| --- | --- |
| `parameters` | Parameter values returned from native working storage |
| `parameter_offsets` | Parameter block boundaries in flattened storage |
| `predicted` | Final observation model outputs |
| `residuals` | Unweighted observation residuals |
| `final_cost` | Native objective including weights, loss functions, and regularization |
| `constraint_values` | Final signed nonlinear constraint outputs in registration and output order |

Parameter blocks and model outputs follow registration order.

Predictions and residuals are available only when final model
evaluation completes successfully. Otherwise, both remain
unset.

The final cost is available when the native optimizer reports or evaluates a finite, non-negative objective value. NLopt re-evaluates the objective at the returned parameters when its termination permits a candidate estimate.

Nonlinear constraint values are available when all final constraint evaluations succeed. They remain separate from the observation results.

For problems without weighting, robust loss, or regularization:
$$
C(x) = \frac{1}{2}\sum_i r_i(x)^2
$$

### Solution Status

| Member | Meaning |
| --- | --- |
| `converged` | Optimizer-specific convergence status |
| `solution_usable` | Optimizer-specific usability status |
| `constraints_met` | All registered nonlinear constraints satisfy their tolerances |
| `target_met` | All specified target tolerances are satisfied |
| `termination` | Native termination reason or all-fixed status |
| `message` | Native solver diagnostic |
| `evaluation_message` | Model, objective, or constraint evaluation diagnostic |

`target_met` is unset when target acceptance is not requested
or cannot be evaluated.

A usable solution may exist without convergence or target
satisfaction.

For Ceres, convergence and usability reflect the native Ceres summary. For NLopt, `converged` is true only for `FTOL_REACHED` or `XTOL_REACHED`. An objective threshold or evaluation/time limit is not classified as convergence. A positive native status or `ROUNDOFF_LIMITED` may produce a usable solution if the returned parameters are finite, within bounds, and the final objective and nonlinear constraints are successfully evaluated and feasible. An all-fixed problem is usable when its objective and constraints meet these requirements; its termination is `NO_FREE_PARAMETERS` and no numerical convergence is reported.

`constraints_met` is unset if no nonlinear constraints are registered or if final constraint evaluation is unavailable. A false value excludes the estimate from usable results. Usability does not guarantee successful final observation output evaluation.

Parameter values returned with an unusable solution must not
be treated as a verified estimate.

Convergence does not establish uniqueness, identifiability,
or global optimality.

### Backend and Timing Diagnostics

| Member | Meaning |
| --- | --- |
| `requested_backend` | Requested execution backend |
| `requested_nlopt_algorithm` | Requested native NLopt algorithm name |
| `nlopt_result_code` | Native NLopt termination code, when invoked |
| `num_objective_evaluations` | Native NLopt objective evaluation count |
| `requested_linear_solver` | Requested linear solver |
| `linear_solver_used` | Native linear solver used when a linear solve was recorded |
| `linear_algebra_library` | Native numerical library reported by Ceres |
| `num_linear_solves` | Number of native linear solver calls |
| `num_iterations` | Last recorded minimizer iteration number |
| `total_solver_time` | Native Ceres solve time or elapsed time of NLopt `optimize()` |
| `linear_solver_time` | Time spent in the native linear solver |
| `residual_evaluation_time` | Residual-only evaluation time |
| `jacobian_evaluation_time` | Residual and Jacobian evaluation time |

All timing values are expressed in seconds. Unavailable diagnostics remain unset. Ceres-specific linear solver selection, linear algebra library, linear solver count, iteration count, and separate residual/Jacobian timings are not reported for NLopt. NLopt's objective evaluation count is not an iteration count.

Native solver timing does not include the complete Invergent solve operation. Backend diagnostics alone do not establish GPU kernel execution.

### Parameter Block Access

`parameter_block(id)` returns a read-only view of the
corresponding parameter block.

An invalid identifier raises `std::out_of_range`.

The view remains valid only while the owning result and its
underlying parameter storage remain valid.

## Error Handling

| Condition | Behavior |
| --- | --- |
| CUDA requested in a CPU-only build | `std::invalid_argument` |
| CUDA runtime unavailable | `std::runtime_error` |
| Invalid parameters | `std::invalid_argument` |
| Invalid model or nonlinear constraint registration | `std::invalid_argument` |
| NLopt with CUDA or incompatible Ceres-specific options | `std::invalid_argument` |
| Unsupported NLopt algorithm configuration | Native invalid-argument diagnostic |
| Invalid solver configuration | `std::invalid_argument` |
| Problem without registered models | `std::invalid_argument` |
| Invalid result block identifier | `std::out_of_range` |
| Model or constraint exception | Original exception is propagated |
| NLopt objective or constraint evaluation failure | Forced stop with `evaluation_message` |
| NLopt out of memory | `std::bad_alloc` |
| Solver termination without convergence | Reported through `Result` |
| Native solver failure | Reported through `Result` |
| Unsuccessful final model evaluation | Reported through `evaluation_message` |

A failure to converge is not necessarily an exceptional
condition.

Native diagnostics must be preserved. Missing numerical
results must not be replaced with fabricated values.

## Ownership and Thread Safety

The problem owns registered definitions and stored callables.
Copied problems share ownership of their model callables.

References captured by a callable must remain valid throughout
its evaluation lifetime.

The problem must not be modified while a solve operation uses it.

Models and their captured state must support concurrent
evaluation when used with multithreaded solvers.

Result storage belongs to the returned result object.

## Planned API Extensions

The following capabilities require additional public contracts
before implementation:

- Parameter sensitivity and identifiability.
- Parameter uncertainty estimation.

Exact interfaces for these capabilities are not defined by the current API.