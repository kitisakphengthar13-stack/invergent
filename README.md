# Invergent

A C++ library for solving inverse problems and estimating unknown parameters, with Python bindings and optional CUDA acceleration.

## Overview

Invergent aims to provide tools for estimating unknown parameters from observed data and mathematical models using numerical optimization.

The library is designed to run on the CPU by default, with optional CUDA acceleration for supported operations.

## Dependencies

- Eigen
- Ceres Solver
- NLopt

Optional dependencies:

- CUDA Toolkit
- NVIDIA cuDSS
- pybind11

Development dependencies:

- GoogleTest
- Google Benchmark

## Development Status

Invergent is currently in early development. The build system and core dependencies are configured, and CPU and CUDA dependency tests have passed.

The C++ API is under development. Python bindings will be implemented after the C++ API.

## License

Invergent is licensed under the [MIT License](LICENSE).

Third-party dependencies are subject to their respective licenses.