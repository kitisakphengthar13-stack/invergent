#include <benchmark/benchmark.h>
#include <invergent/invergent.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

namespace {

    using namespace invergent;

    struct BenchmarkProblem {
        Problem problem;
        std::vector<double> reference;
        std::size_t residual_count = 0;
        std::size_t jacobian_nonzeros = 0;
    };

    std::vector<double> reference_parameters(std::size_t count) {
        std::vector<double> values(count);

        for (std::size_t i = 0; i < count; ++i) {
            values[i] = 1.0 + 0.01 * (i % 17);
        }

        return values;
    }

    // Every residual depends on every parameter.
    BenchmarkProblem make_dense_problem(std::size_t count) {
        BenchmarkProblem data;

        data.reference = reference_parameters(count);
        data.residual_count = 2 * count;
        data.jacobian_nonzeros = data.residual_count * count;

        const double scale = 0.25 / static_cast<double>(count);

        const double shift = scale * std::accumulate(
            data.reference.begin(),
            data.reference.end(),
            0.0
        );

        std::vector<double> target(data.residual_count);

        for (std::size_t i = 0; i < count; ++i) {
            const double x = data.reference[i];
            const double value = x + 0.05 * x * x;

            target[i] = value + shift;
            target[count + i] = value - shift;
        }

        const auto id = data.problem.add_parameters({
            .initial = std::vector<double>(count, 0.0)
            });

        data.problem.add_model(
            { id },
            std::move(target),
            [count, scale](auto const* const* p, auto y) {
                using Scalar =
                    typename decltype(y)::element_type;

                Scalar sum(0.0);

                for (std::size_t i = 0; i < count; ++i) {
                    sum += p[0][i];
                }

                const Scalar shift = Scalar(scale) * sum;

                for (std::size_t i = 0; i < count; ++i) {
                    const auto x = p[0][i];
                    const auto value =
                        x + Scalar(0.05) * x * x;

                    y[i] = value + shift;
                    y[count + i] = value - shift;
                }

                return true;
            }
        );

        return data;
    }

    // Each grid parameter has an observation and neighboring edges.
    BenchmarkProblem make_sparse_problem(std::size_t side) {
        BenchmarkProblem data;

        const std::size_t count = side * side;

        data.reference = reference_parameters(count);

        std::vector<ParameterId> ids;
        ids.reserve(count);

        for (std::size_t i = 0; i < count; ++i) {
            ids.push_back(
                data.problem.add_parameters({
                    .initial = { 0.0 }
                    })
            );
        }

        // Nonlinear observation for each grid parameter.
        for (std::size_t i = 0; i < count; ++i) {
            const double x = data.reference[i];

            data.problem.add_model(
                { ids[i] },
                { x + 0.05 * x * x },
                [](auto const* const* p, auto y) {
                    const auto x = p[0][0];

                    y[0] = x + 0.05 * x * x;
                    return true;
                }
            );

            ++data.residual_count;
            ++data.jacobian_nonzeros;
        }

        // Shared parameters preserve the grid's sparse structure.
        const auto add_edge = [&](std::size_t a, std::size_t b) {
            data.problem.add_model(
                { ids[a], ids[b] },
                { data.reference[a] - data.reference[b] },
                [](auto const* const* p, auto y) {
                    y[0] = p[0][0] - p[1][0];
                    return true;
                }
            );

            ++data.residual_count;
            data.jacobian_nonzeros += 2;
            };

        for (std::size_t row = 0; row < side; ++row) {
            for (std::size_t col = 0; col < side; ++col) {
                const std::size_t i = row * side + col;

                if (col + 1 < side) {
                    add_edge(i, i + 1);
                }

                if (row + 1 < side) {
                    add_edge(i, i + side);
                }
            }
        }

        return data;
    }

    void BM_Inversion(
        benchmark::State& state,
        Backend backend,
        LinearSolver solver
    ) {
        const auto size = static_cast<std::size_t>(state.range(0));
        const bool dense = solver == LinearSolver::DenseQR;

        const auto data = dense
            ? make_dense_problem(size)
            : make_sparse_problem(size);

        const SolverOptions options{
            .linear_solver = solver,
            .num_threads = 4,
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12,
            .target_tolerances =
                std::vector<double>(data.residual_count, 1e-6),
            .backend = backend
        };

        if (backend == Backend::CUDA) {
            const auto status = cuda_status();

            if (!status.available()) {
                state.SkipWithError(status.error.c_str());
                return;
            }
        }

        const char* expected_solver =
            dense ? "DENSE_QR" : "SPARSE_NORMAL_CHOLESKY";

        const char* expected_library = dense
            ? (backend == Backend::CUDA ? "CUDA" : "EIGEN")
            : (backend == Backend::CUDA
                ? "CUDA_SPARSE"
                : "EIGEN_SPARSE");

        double total_solver_ms = 0.0;
        double linear_solver_ms = 0.0;
        double residual_ms = 0.0;
        double jacobian_ms = 0.0;
        double iterations = 0.0;
        double linear_solves = 0.0;
        double max_parameter_error = 0.0;
        double max_final_cost = 0.0;

        for (auto _ : state) {
            // Measure the complete Invergent solve operation.
            const auto start = std::chrono::steady_clock::now();

            const auto result = solve(data.problem, options);

            const auto end = std::chrono::steady_clock::now();

            state.SetIterationTime(
                std::chrono::duration<double>(end - start).count()
            );

            // Numerical validation runs outside the measured interval.
            if (!result.solution_usable) {
                state.SkipWithError(result.message.c_str());
                return;
            }

            if (!result.target_met.value_or(false)) {
                state.SkipWithError("Target tolerance was not met.");
                return;
            }

            if (result.parameters.size() != data.reference.size()) {
                state.SkipWithError("Unexpected parameter count.");
                return;
            }

            if (result.linear_solver_used.value_or("") != expected_solver ||
                result.linear_algebra_library.value_or("") != expected_library) {
                state.SkipWithError("Unexpected native solver configuration.");
                return;
            }

            if (!result.total_solver_time ||
                !result.linear_solver_time ||
                !result.residual_evaluation_time ||
                !result.jacobian_evaluation_time ||
                !result.num_iterations ||
                !result.num_linear_solves ||
                *result.num_linear_solves <= 0 ||
                !result.final_cost) {
                state.SkipWithError("Required solver diagnostics are unavailable.");
                return;
            }

            for (std::size_t i = 0; i < data.reference.size(); ++i) {
                const double error = std::abs(
                    result.parameters[i] - data.reference[i]
                );

                if (!std::isfinite(error) || error > 1e-6) {
                    state.SkipWithError("Parameter recovery failed.");
                    return;
                }

                max_parameter_error =
                    std::max(max_parameter_error, error);
            }

            total_solver_ms += *result.total_solver_time * 1000.0;
            linear_solver_ms += *result.linear_solver_time * 1000.0;
            residual_ms += *result.residual_evaluation_time * 1000.0;
            jacobian_ms += *result.jacobian_evaluation_time * 1000.0;

            iterations += *result.num_iterations;
            linear_solves += *result.num_linear_solves;

            max_final_cost =
                std::max(max_final_cost, *result.final_cost);
        }

        const double runs = static_cast<double>(state.iterations());

        state.counters["parameters"] =
            static_cast<double>(data.reference.size());

        state.counters["residuals"] =
            static_cast<double>(data.residual_count);

        state.counters["jacobian_nnz"] =
            static_cast<double>(data.jacobian_nonzeros);

        state.counters["ceres_ms"] = total_solver_ms / runs;
        state.counters["linear_ms"] = linear_solver_ms / runs;
        state.counters["residual_ms"] = residual_ms / runs;
        state.counters["jacobian_ms"] = jacobian_ms / runs;

        state.counters["solver_iterations"] = iterations / runs;
        state.counters["linear_solves"] = linear_solves / runs;

        state.counters["max_parameter_error"] = max_parameter_error;
        state.counters["max_final_cost"] = max_final_cost;

        state.SetLabel(expected_library);
    }

    BENCHMARK_CAPTURE(
        BM_Inversion,
        DenseQR_CPU,
        Backend::CPU,
        LinearSolver::DenseQR
    )
        ->Arg(32)
        ->Arg(128)
        ->Arg(512)
        ->Arg(1024)
        ->ArgName("parameters")
        ->UseManualTime()
        ->Unit(benchmark::kMillisecond);

    BENCHMARK_CAPTURE(
        BM_Inversion,
        Sparse_CPU,
        Backend::CPU,
        LinearSolver::SparseNormalCholesky
    )
        ->Arg(8)
        ->Arg(32)
        ->Arg(64)
        ->Arg(128)
        ->ArgName("side")
        ->UseManualTime()
        ->Unit(benchmark::kMillisecond);

#ifdef INVERGENT_ENABLE_CUDA

    BENCHMARK_CAPTURE(
        BM_Inversion,
        DenseQR_CUDA,
        Backend::CUDA,
        LinearSolver::DenseQR
    )
        ->Arg(32)
        ->Arg(128)
        ->Arg(512)
        ->Arg(1024)
        ->ArgName("parameters")
        ->UseManualTime()
        ->Unit(benchmark::kMillisecond);

    BENCHMARK_CAPTURE(
        BM_Inversion,
        Sparse_CUDA,
        Backend::CUDA,
        LinearSolver::SparseNormalCholesky
    )
        ->Arg(8)
        ->Arg(32)
        ->Arg(64)
        ->Arg(128)
        ->ArgName("side")
        ->UseManualTime()
        ->Unit(benchmark::kMillisecond);

#endif

} // namespace

BENCHMARK_MAIN();