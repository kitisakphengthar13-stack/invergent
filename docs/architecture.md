# Numerical Architecture

Invergent accepts mathematical forward models and observations and estimates their unknown parameters. The C++ implementation is shared by the C++ and Python interfaces.

## Problem and Solver Flow

```mermaid
flowchart TD
    A[C++ or Python API] --> B[Problem definition]
    B --> C{Optimizer}
    C --> D[Ceres least squares]
    C --> E[NLopt scalar objective and constraints]
    D --> F[Candidate parameters]
    E --> F
    F --> G[Final observations and diagnostics]
    G --> H[Optional parameter analysis]
    H --> I[Result]
```

The Direct and Structured interfaces use the same numerical representation. Structured problems preserve parameter blocks and their dependencies so models can share parameters without losing sparsity. Observations, regularization and nonlinear constraints are distinct. Only observation models contribute to the returned predictions, residuals and target acceptance.

## Numerical Backends

| Component | Role |
| --- | --- |
| Ceres | Default nonlinear least-squares optimizer; residual and Jacobian evaluation |
| Eigen | CPU linear algebra and post-solve matrix decompositions |
| NLopt | Explicitly selected CPU optimization, including derivative-free methods, global search and nonlinear constraints |
| CUDA and cuDSS | Accelerated Ceres dense QR and sparse normal Cholesky linear solves |

NLopt minimizes the same scalar objective as Ceres, including observation weights, robust loss and regularization. It receives the objective gradient when requested. Nonlinear constraints are evaluated separately from the objective. Only free parameter coordinates enter NLopt, while returned results retain the complete registered parameter blocks.

See [C++ API](cpp-api.md#nlopt-optimization) and [Python API](python-api.md#solver-configuration) for solver selection. Algorithm-specific requirements remain those of NLopt.

## Differentiation and Execution

Automatic differentiation is available in C++; numerical and analytical differentiation are available in both languages. Forward models and derivatives run on the CPU, including when CUDA is selected. CUDA accelerates the supported linear solvers; it does not execute arbitrary user callbacks. See [CUDA Acceleration](cuda.md).

Both execution backends solve the same mathematical problem. Neither the backend selection nor post-solve analysis changes the meaning of the objective.

## Results and Analysis

The result distinguishes convergence, solution usability, target satisfaction, nonlinear constraint feasibility and local identifiability. Model outputs and raw residuals retain their original units; the optimization objective includes the configured weighting, loss and regularization.

Optional post-solve analysis evaluates the raw and weighted observation Jacobians at the returned parameters, excluding fixed coordinates, regularization and nonlinear constraints. Eigen dense SVD and sparse QR provide rank diagnostics. Dense SVD materializes a dense Jacobian, while sparse QR preserves sparsity during rank estimation. Requested covariance matrices are dense. Analysis runs on the CPU and is distinct from optimizer convergence.

See [Mathematical Scope](scope.md#numerical-limitations) and the [analysis API](cpp-api.md#parameter-analysis) for numerical conditions and result interpretation.
