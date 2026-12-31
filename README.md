# Invergent

Invergent is an open-source C++ library for numerical inverse problems and parameter estimation. It is designed to recover unknown parameters from mathematical models and observed data.

The library supports nonlinear least-squares problems with parameter bounds, weighted observations, robust loss functions, regularization, shared parameter blocks, and automatic, numerical, and analytical differentiation. Complementary NLopt optimization supports derivative-free methods, gradient-based methods, global search, and nonlinear constraints.

## Development Status

Invergent is in early development. The native C++ implementation supports CPU execution and optional CUDA acceleration through Ceres. NLopt optimization runs on the CPU. Optional post-solve analysis provides parameter sensitivity, local identifiability diagnostics, and uncertainty estimates. Native core baseline verification is complete for the tested CPU and CUDA configurations. Python bindings are next, followed by binary packaging and distribution.

See [Testing and Validation](docs/testing.md) for the verification results and [Building Invergent](docs/build.md) for build requirements and the planned distribution strategy.

## License

Invergent is licensed under the [MIT License](LICENSE).