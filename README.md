# Invergent

Invergent is an open-source C++ library for numerical inverse problems and parameter estimation. It is designed to recover unknown parameters from mathematical models and observed data.

The library supports nonlinear least-squares problems with parameter bounds, weighted observations, robust loss functions, regularization, shared parameter blocks, and automatic, numerical, and analytical differentiation. Complementary NLopt optimization supports derivative-free methods, gradient-based methods, global search, and nonlinear constraints.

## Development Status

Invergent is in early development. The native C++ implementation supports CPU execution and optional CUDA acceleration through Ceres. NLopt optimization runs on the CPU. Optional post-solve analysis provides parameter sensitivity, local identifiability diagnostics, and uncertainty estimates. Python bindings are planned.

## License

Invergent is licensed under the [MIT License](LICENSE).