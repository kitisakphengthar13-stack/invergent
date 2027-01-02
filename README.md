# Invergent

Invergent estimates unknown continuous parameters from mathematical models and observed data. It provides a native C++ API and Python bindings for nonlinear inverse problems and parameter estimation.

## Features

- Nonlinear least squares with bounds, fixed parameters, shared parameter blocks, observation weights, robust loss and regularization.
- Automatic, numerical and analytical differentiation in C++; numerical and analytical differentiation in Python.
- Local, derivative-free and global optimization, including nonlinear equality and inequality constraints through NLopt.
- Sensitivity, local identifiability and uncertainty analysis.
- CPU execution and optional CUDA acceleration for supported linear solvers.

## Installation

Version 0.1.0 provides Windows x64 Release C++ packages and CPython 3.14 x64 wheels.

### Python

CPU:

```powershell
python -m pip install invergent
```

CUDA 13:

```powershell
python -m pip install invergent-cu13
```

Install only one distribution per environment. Both use the import name `invergent`. NumPy and the required NVIDIA runtime packages are installed through pip. CUDA requires a compatible NVIDIA driver, not a separately installed CUDA Toolkit or cuDSS SDK.

### C++

Download the CPU or CUDA package from the [GitHub release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0).
The packages contain the static library, headers and CMake configuration. External native dependencies are required. See the [installation guide](docs/build.md#c-installation) for CMake integration.

## Quick Start

### Python

```python
import invergent as inv

result = inv.solve(
    model=lambda p: [p[0] ** 2],
    target=[25.0],
    parameters=inv.Parameters(initial=[2.0]),
)

if not result.solution_usable:
    raise RuntimeError(result.message)

print(result.parameters)  # Approximately [5.]
```

### C++

```cpp
#include <invergent/invergent.hpp>
#include <iostream>

int main() {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] * p[0];
            return true;
        },
        {25.0},
        {.initial = {2.0}}
    );

    if (!result.solution_usable) {
        std::cerr << result.message << '\n';
        return 1;
    }

    std::cout << result.parameters[0] << '\n'; // Approximately 5
}
```

## Documentation

- [Installation and integration](docs/build.md)
- [Python API and examples](docs/python-api.md)
- [C++ API and examples](docs/cpp-api.md)
- [CUDA acceleration](docs/cuda.md)
- [Mathematical scope and numerical limitations](docs/scope.md)
- [Numerical architecture](docs/architecture.md)
- [Validation and benchmarks](docs/testing.md)

## License

Invergent's source is licensed under the [MIT License](LICENSE). Third-party components retain their own terms; see [Third-Party Notices](THIRD_PARTY_NOTICES.md).
