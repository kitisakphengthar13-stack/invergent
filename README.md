# Invergent

Invergent is a C++ library with Python bindings for estimating unknown parameters from mathematical models and observed data.

The library supports nonlinear least-squares problems with parameter bounds, weighted observations, robust loss functions, regularization, shared parameter blocks, and automatic, numerical, and analytical differentiation in C++. The Python API supports numerical and analytical differentiation. Complementary NLopt optimization supports derivative-free methods, gradient-based methods, global search, and nonlinear constraints.

## Development Status

The C++ library supports CPU execution, optional CUDA acceleration through Ceres, and CPU optimization through NLopt. Post-solve analysis provides parameter sensitivity, local identifiability diagnostics, and uncertainty estimates.

The C++ core and Python bindings have been validated in CPU and CUDA Debug and Release builds. Native CMake installation and Windows x64 Python 3.14 CPU and CUDA wheels have been built and tested locally. Public releases have not yet been published.

See [C++ API](docs/cpp-api.md) and [Python API](docs/python-api.md) for usage.

See [Testing and Validation](docs/testing.md) for the verification results and [Building Invergent](docs/build.md) for build requirements and the packaging and distribution instructions.

## License

Invergent is licensed under the [MIT License](LICENSE). See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for dependency licenses.