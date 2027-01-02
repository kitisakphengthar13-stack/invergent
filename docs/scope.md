# Project Scope

## Objective

Invergent is a C++ library for solving numerical inverse problems
and estimating unknown parameters from mathematical models and
observed data.

Forward models are provided by the caller and are not restricted to a
particular application domain.

## Mathematical Formulation

Given a forward model $F$, unknown parameters $x$, and observed
data $y$, the inverse problem is formulated as:

$$
r(x) = F(x) - y
$$

$$
x^* = \arg\min_x \frac{1}{2}\|r(x)\|_2^2
$$

Subject to parameter bounds:

$$
l \leq x \leq u
$$

Nonlinear least squares is the primary formulation. Extended
formulations may incorporate observation weights, robust loss
functions, regularization, and nonlinear constraints.

The objective is to estimate parameters that best explain the
observed data under the specified model and constraints.

## Functional Scope

### Problem Definition

- User-defined forward models.
- Continuous real-valued parameters and observations.
- Multiple parameter blocks and model outputs.
- Shared parameters across multiple models.
- Parameter bounds and fixed parameters.
- Weighted observations and regularization.

### Differentiation

- Automatic differentiation in C++.
- Numerical differentiation.
- Analytical differentiation.

### Numerical Optimization

- Linear and nonlinear least-squares problems.
- Dense and sparse numerical solvers.
- Local optimization.
- Derivative-free optimization.
- Global search.
- Nonlinear equality and inequality constraints.
- Robust estimation.

### Result Analysis

- Estimated parameters and model predictions.
- Residuals and objective values.
- Convergence and termination diagnostics.
- Target satisfaction within specified tolerances.
- Observation Jacobians and parameter sensitivity.
- Local identifiability analysis through numerical rank and optional null-space estimation.
- Local parameter uncertainty estimation for supported weighted least-squares problems.

### Computational Execution

- CPU execution as the default.
- Multithreaded computation where supported.
- Optional CUDA acceleration.
- Preservation of sparse problem structures.
- Scalable computation subject to backend capabilities and
  available computational resources.

### Language Interfaces

- Native C++ API.
- Python bindings exposing the C++ implementation, with numerical and analytical differentiation.

## Design Constraints

- Numerical least squares remains the primary problem-solving
  approach.
- Additional optimization methods must serve inverse problems
  and parameter estimation.
- Established numerical libraries should be used where suitable.
- CPU and CUDA execution must preserve the mathematical meaning
  of the problem.
- Python bindings must reuse the C++ implementation.
- Input data, parameter constraints, and result semantics must
  be preserved.

## Numerical Limitations

An inverse problem may be ill-conditioned, underdetermined,
overdetermined, or inconsistent.

Solver convergence does not guarantee exact parameter recovery,
a unique solution, or a global optimum.

Parameter estimates depend on the forward model, observations,
initial values, constraints, numerical conditioning, and the
selected optimization method.

Identifiability diagnostics describe the local weighted observation Jacobian at the returned parameters, not global uniqueness. Regularization, robust loss, and nonlinear constraints do not contribute to this data-only Jacobian.

Uncertainty uses a local linearized covariance model for independent observations with variance inversely proportional to their positive weights. Covariance is unavailable for rank-deficient problems, nonconverged estimates, active bounds on free coordinates, nonlinear constraints, regularization, and robust loss. Estimating noise variance from residuals also requires positive residual degrees of freedom.

CUDA acceleration is limited to supported operations and does
not guarantee improved performance for every problem.

## Out of Scope

- Symbolic mathematics.
- General-purpose linear algebra.
- General-purpose optimization unrelated to inverse problems.
- Standalone numerical integration.
- Standalone differential equation solvers.
- Domain-specific simulation engines.
- Machine learning frameworks.
- Computer vision algorithms.
- Combinatorial and discrete optimization.
- General-purpose GPU computing.

Domain-specific forward models are provided by users or external
libraries. Invergent is responsible for parameter estimation,
not the implementation of those models.