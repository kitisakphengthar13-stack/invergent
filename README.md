# Invergent

Invergent is a C++ library for estimating unknown parameters from mathematical models and observed data.

The library supports nonlinear least-squares problems with parameter bounds, weighted observations, robust loss functions, regularization, shared parameter blocks, and automatic, numerical, and analytical differentiation. Complementary NLopt optimization supports derivative-free methods, gradient-based methods, global search, and nonlinear constraints.

## Development Status

The C++ library supports CPU execution, optional CUDA acceleration through Ceres, and CPU optimization through NLopt. Post-solve analysis provides parameter sensitivity, local identifiability diagnostics, and uncertainty estimates.

Native CPU and CUDA baseline verification is complete. Python bindings and binary distribution are planned.

See [Testing and Validation](docs/testing.md) for the verification results and [Building Invergent](docs/build.md) for build requirements and the planned distribution strategy.

## License

Invergent is licensed under the [MIT License](LICENSE). See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for dependency licenses.