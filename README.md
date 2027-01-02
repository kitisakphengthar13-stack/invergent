# Invergent

Invergent is a C++ library with Python bindings for estimating unknown parameters from mathematical models and observed data.

The library supports nonlinear least-squares problems with parameter bounds, weighted observations, robust loss functions, regularization, shared parameter blocks, and automatic, numerical, and analytical differentiation in C++. The Python API supports numerical and analytical differentiation. Complementary NLopt optimization supports derivative-free methods, gradient-based methods, global search, and nonlinear constraints.

## Development Status

The C++ library supports CPU execution, optional CUDA acceleration through Ceres, and CPU optimization through NLopt. Post-solve analysis provides parameter sensitivity, local identifiability diagnostics, and uncertainty estimates.

The C++ core and Python bindings have been validated in CPU and CUDA Debug and Release builds. Version 0.1.0 is available on GitHub and PyPI. The published binaries target Windows x64, with Python wheels for CPython 3.14.

See [C++ API](docs/cpp-api.md) and [Python API](docs/python-api.md) for usage.

See [Testing and Validation](docs/testing.md) for the verification results and [Building Invergent](docs/build.md) for build requirements and the packaging and distribution instructions.

## Installation

For C++, download the CPU or CUDA package from the
[GitHub release](https://github.com/kitisakphengthar13-stack/invergent/releases/tag/v0.1.0) and follow the
[native CMake installation instructions](docs/build.md#native-cmake-installation).

For Python, install one of the following distributions:

CPU:

```powershell
pip install invergent
```

CUDA 13:

```powershell
pip install invergent-cu13
```

Both distributions use the same Python import, `import invergent`.
Do not install both in the same environment. CUDA requires a compatible
NVIDIA driver. The CUDA runtime packages are installed through pip.

## License

Invergent is licensed under the [MIT License](LICENSE). See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for dependency licenses.