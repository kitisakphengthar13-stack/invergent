# CUDA Acceleration

Invergent optionally accelerates supported nonlinear least-squares linear solves through NVIDIA CUDA. CPU execution is the default, including in a CUDA-enabled package.

## Requirements

- A CUDA-enabled Invergent distribution.
- A compatible NVIDIA GPU and driver.
- Python: install `invergent-cu13`; required NVIDIA runtime packages are installed through pip. A separate CUDA Toolkit or cuDSS SDK installation is not required.
- C++: use the CUDA package with compatible CUDA Toolkit, cuDSS and native dependencies as described in [Installation](build.md#c-installation).

Installing runtime libraries does not enable CUDA in a CPU-only build.

## Check Availability and Select CUDA

### Python

```python
import invergent as inv

status = inv.cuda_status()
if not status.available():
    raise RuntimeError(status.error)

options = inv.SolverOptions()
options.backend = inv.Backend.CUDA
options.linear_solver = inv.LinearSolver.DenseQR

result = inv.solve(
    model=lambda x: [x[0] ** 2],
    target=[25.0],
    parameters=inv.Parameters(initial=[2.0]),
    options=options,
)
print(result.parameters)
```

### C++

```cpp
#include <invergent/invergent.hpp>
#include <iostream>

int main() {
    const auto status = invergent::cuda_status();
    if (!status.available()) {
        std::cerr << status.error << '\n';
        return 1;
    }

    invergent::SolverOptions options;
    options.backend = invergent::Backend::CUDA;
    options.linear_solver = invergent::LinearSolver::DenseQR;

    const auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] * p[0];
            return true;
        },
        {25.0},
        {.initial = {2.0}},
        options
    );

    if (!result.solution_usable) {
        std::cerr << result.message << '\n';
        return 1;
    }

    std::cout << result.parameters[0] << '\n';
}
```

`build_enabled` indicates compile-time support; `device_count` reports visible devices when enumeration succeeds; `error` explains unavailable support or runtime errors. `available()` indicates CUDA support and at least one visible device, not guaranteed successful GPU computation.

## Supported Linear Solvers

| Solver | CPU implementation | CUDA implementation |
| --- | --- | --- |
| DenseQR | Eigen | CUDA |
| SparseNormalCholesky | Eigen Sparse | cuDSS |

Select the linear solver independently of the backend. Both use the same mathematical problem definition, differentiation methods and result representation. Unsupported CUDA configurations raise errors without silent fallback.

## What Runs on the GPU?

- Supported Ceres linear solves use the GPU when CUDA is selected.
- Forward model evaluation, automatic or numerical differentiation, analytical Jacobian callbacks and post-solve sensitivity, identifiability and uncertainty analysis run on the CPU.
- NLopt runs exclusively on the CPU, including in CUDA-enabled builds. Nonlinear equality and inequality constraints require NLopt.
- Data transfers are managed by Ceres. GPU-resident public parameter/result arrays, custom CUDA kernels and multi-GPU execution are not exposed.

## Numerical Behavior and Performance

CUDA uses double precision. CPU and CUDA results are compared with numerical tolerances, not required to be bitwise identical. CUDA acceleration does not guarantee faster convergence, greater accuracy or a speedup; model evaluation, problem size, sparsity, data transfers and hardware affect total solve time.

Inspect `result.requested_backend`, `result.linear_solver_used`, `result.linear_algebra_library`, `result.num_linear_solves` and timing diagnostics. Unavailable fields remain unset. Backend diagnostics do not establish that GPU kernels executed; use profiling to verify GPU activity if needed.

See [Validation and Benchmarks](testing.md) for measured workloads, hardware and limitations.
