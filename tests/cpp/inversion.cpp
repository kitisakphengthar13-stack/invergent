#include <gtest/gtest.h>
#include <cmath>
#include <stdexcept>
#include <invergent/invergent.hpp>
#include <limits>
#include <span>
#include <vector>
#include <algorithm>
#include <chrono>
#include <optional>
#include <memory>
#include <thread>
#include <utility>

namespace {

    template<typename T>
    concept HasParameterBlockView = requires(T&& result) {
        std::forward<T>(result).parameter_block(0);
    };

    static_assert(HasParameterBlockView<invergent::Result&>);
    static_assert(HasParameterBlockView<const invergent::Result&>);
    static_assert(!HasParameterBlockView<invergent::Result>);
    static_assert(!HasParameterBlockView<const invergent::Result>);

} // namespace

TEST(Inversion, AlphaBlending) {
    auto model = [](auto p, auto y) {
        y[0] = (1.0 - p[0]) * 20.0 + p[0] * 100.0;
        return true;
        };

    auto result = invergent::solve(
        model,
        { 68.0 },
        {
            .initial = { 0.2 },
            .lower = { 0.0 },
            .upper = { 1.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 0.6, 1e-6);
}

TEST(Inversion, NonlinearEquations) {
    auto model = [](auto p, auto y) {
        y[0] = p[0] * p[0] + p[1] * p[1];
        y[1] = p[0] - p[1];
        return true;
        };

    auto result = invergent::solve(
        model,
        { 25.0, 1.0 },
        {
            .initial = { 1.0, 1.0 },
            .lower = { 0.0, 0.0 }
        },
        {
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 4.0, 1e-6);
    EXPECT_NEAR(result.parameters[1], 3.0, 1e-6);
}

TEST(Inversion, DirectAndStructuredConsistency) {
    auto model = [](auto p, auto y) {
        y[0] = p[0] * p[0];
        return true;
        };

    auto direct = invergent::solve(
        model,
        { 9.0 },
        { .initial = { 1.0 } }
    );

    invergent::Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 9.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] * p[0][0];
            return true;
        }
    );

    auto structured = invergent::solve(problem);

    ASSERT_TRUE(direct.solution_usable);
    ASSERT_TRUE(structured.solution_usable);

    EXPECT_NEAR(
        direct.parameters[0],
        structured.parameter_block(id)[0],
        1e-12
    );
}

TEST(Inversion, SharedParameterBlocks) {
    invergent::Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 1.0 }
        });

    const auto b = problem.add_parameters({
        .initial = { 2.0 }
        });

    problem.add_model(
        { a, b },
        { 5.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] + p[1][0];
            return true;
        }
    );

    problem.add_model(
        { b },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    auto result = invergent::solve(
        problem,
        {
            .linear_solver =
                invergent::LinearSolver::SparseNormalCholesky
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameter_block(a)[0], 2.0, 1e-6);
    EXPECT_NEAR(result.parameter_block(b)[0], 3.0, 1e-6);

    auto repeated = invergent::solve(
        problem,
        {
            .linear_solver =
                invergent::LinearSolver::SparseNormalCholesky
        }
    );

    ASSERT_TRUE(repeated.solution_usable);

    EXPECT_NEAR(
        result.parameter_block(a)[0],
        repeated.parameter_block(a)[0],
        1e-12
    );

    EXPECT_NEAR(
        result.parameter_block(b)[0],
        repeated.parameter_block(b)[0],
        1e-12
    );
}

TEST(Inversion, NumericalDifferentiation) {
    auto model = [](
        std::span<const double> p,
        std::span<double> y
        ) {
            y[0] = p[0] * p[0] * p[0] / 3.0;
            return true;
        };

    auto result = invergent::solve<invergent::Diff::Numeric>(
        model,
        { 9.0 },
        { .initial = { 1.0 } }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
}

TEST(Inversion, BestFitIsNotExactRecovery) {
    auto model = [](auto p, auto y) {
        y[0] = p[0] * p[0];
        y[1] = p[0] * p[0];
        return true;
        };

    auto result = invergent::solve(
        model,
        { 1.0, 3.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 }
        },
        {
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12,
            .target_tolerances = { 1e-6, 1e-6 }
        }
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.target_met.has_value());
    ASSERT_TRUE(result.final_cost.has_value());

    EXPECT_FALSE(*result.target_met);
    EXPECT_NEAR(result.parameters[0], std::sqrt(2.0), 1e-6);
    EXPECT_NEAR(*result.final_cost, 1.0, 1e-10);
}

TEST(Inversion, FixedParameter) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            return true;
        },
        { 5.0 },
        {
            .initial = { 1.0, 3.0 },
            .fixed_indices = { 1 }
        }
    );

    ASSERT_TRUE(result.solution_usable);

    EXPECT_NEAR(result.parameters[0], 2.0, 1e-6);
    EXPECT_DOUBLE_EQ(result.parameters[1], 3.0);
}

TEST(Inversion, InvalidBounds) {
    invergent::Problem problem;

    invergent::Parameters parameters{
        .initial = { 1.0 },
        .lower = { 2.0 }
    };

    EXPECT_THROW(
        problem.add_parameters(parameters),
        std::invalid_argument
    );
}

TEST(Inversion, PreservesModelException) {
    auto model = [](auto, auto) -> bool {
        throw std::logic_error("Model evaluation failed.");
        };

    EXPECT_THROW(
        (void)invergent::solve(model, { 3.0 }, { .initial = { 1.0 } }),
        std::logic_error
    );
}

TEST(Inversion, ResultOrdering) {
    invergent::Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 1.0, 1.0 }
        });

    const auto b = problem.add_parameters({
        .initial = { 1.0 }
        });

    // Register model dependencies in a different order
    // from the parameter registration order.
    problem.add_model(
        { b, a },
        { 6.0, 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] + p[1][0];
            y[1] = p[1][1];
            return true;
        }
    );

    problem.add_model(
        { b },
        { 4.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    auto result = invergent::solve(problem);

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_EQ(result.parameters.size(), 3u);

    EXPECT_EQ(
        result.parameter_offsets,
        (std::vector<std::size_t>{ 0, 2, 3 })
    );

    EXPECT_NEAR(result.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(result.parameters[1], 3.0, 1e-6);
    EXPECT_NEAR(result.parameters[2], 4.0, 1e-6);

    ASSERT_TRUE(result.predicted.has_value());
    ASSERT_TRUE(result.residuals.has_value());

    ASSERT_EQ(result.predicted->size(), 3u);
    ASSERT_EQ(result.residuals->size(), 3u);

    EXPECT_NEAR((*result.predicted)[0], 6.0, 1e-6);
    EXPECT_NEAR((*result.predicted)[1], 3.0, 1e-6);
    EXPECT_NEAR((*result.predicted)[2], 4.0, 1e-6);

    for (double residual : *result.residuals) {
        EXPECT_NEAR(residual, 0.0, 1e-6);
    }

    EXPECT_FALSE(result.target_met.has_value());
    EXPECT_THROW((void)result.parameter_block(2), std::out_of_range);
}

TEST(Inversion, AllParametersFixed) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            y[1] = p[0] * p[1];
            return true;
        },
        { 4.0, 7.0 },
        {
            .initial = { 2.0, 3.0 },
            .fixed_indices = { 0, 1 }
        },
        {
            .target_tolerances = { 1.0, 1.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost.has_value());
    ASSERT_TRUE(result.predicted.has_value());
    ASSERT_TRUE(result.residuals.has_value());
    ASSERT_TRUE(result.target_met.has_value());

    EXPECT_EQ(result.parameters[0], 2.0);
    EXPECT_EQ(result.parameters[1], 3.0);

    EXPECT_DOUBLE_EQ((*result.predicted)[0], 5.0);
    EXPECT_DOUBLE_EQ((*result.predicted)[1], 6.0);

    EXPECT_DOUBLE_EQ((*result.residuals)[0], 1.0);
    EXPECT_DOUBLE_EQ((*result.residuals)[1], -1.0);

    EXPECT_DOUBLE_EQ(*result.final_cost, 1.0);
    EXPECT_TRUE(*result.target_met);
}

TEST(Inversion, EqualBoundsFixParameter) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            return true;
        },
        { 5.0 },
        {
            .initial = { 1.0, 3.0 },
            .lower = { 0.0, 3.0 },
            .upper = { 10.0, 3.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 2.0, 1e-6);
    EXPECT_EQ(result.parameters[1], 3.0);
}

TEST(Inversion, ActiveParameterBound) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 5.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 },
            .upper = { 3.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost.has_value());

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
    EXPECT_NEAR(*result.final_cost, 2.0, 1e-6);
}

TEST(Inversion, DifferentiationConsistency) {
    auto model = [](auto p, auto y) {
        y[0] = p[0] * p[0] + p[1];
        y[1] = p[1];
        return true;
        };

    const invergent::Parameters parameters{
        .initial = { 1.0, 1.0 },
        .lower = { 0.0, 0.0 }
    };

    auto automatic = invergent::solve<invergent::Diff::Automatic>(
        model,
        { 7.0, 3.0 },
        parameters
    );

    auto numeric = invergent::solve<invergent::Diff::Numeric>(
        model,
        { 7.0, 3.0 },
        parameters
    );

    ASSERT_TRUE(automatic.solution_usable) << automatic.message;
    ASSERT_TRUE(numeric.solution_usable) << numeric.message;

    EXPECT_NEAR(automatic.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(automatic.parameters[1], 3.0, 1e-6);

    EXPECT_NEAR(numeric.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(numeric.parameters[1], 3.0, 1e-6);
}

TEST(Inversion, LinearSolverConsistency) {
    auto model = [](auto p, auto y) {
        y[0] = 2.0 * p[0] + p[1];
        y[1] = p[0] + 3.0 * p[1];
        return true;
        };

    const invergent::Parameters parameters{
        .initial = { 0.0, 0.0 }
    };

    auto dense = invergent::solve(
        model,
        { 7.0, 11.0 },
        parameters,
        {
            .linear_solver = invergent::LinearSolver::DenseQR
        }
    );

    auto sparse = invergent::solve(
        model,
        { 7.0, 11.0 },
        parameters,
        {
            .linear_solver =
                invergent::LinearSolver::SparseNormalCholesky
        }
    );

    ASSERT_TRUE(dense.solution_usable) << dense.message;
    ASSERT_TRUE(sparse.solution_usable) << sparse.message;

    EXPECT_NEAR(dense.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(dense.parameters[1], 3.0, 1e-6);

    EXPECT_NEAR(sparse.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(sparse.parameters[1], 3.0, 1e-6);
}

TEST(Inversion, PreservesInitialParameters) {
    invergent::Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 5.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    auto solved = invergent::solve(problem);

    ASSERT_TRUE(solved.solution_usable) << solved.message;
    EXPECT_NEAR(solved.parameters[0], 5.0, 1e-6);

    // Prevent optimization steps to inspect the stored initial value.
    auto initial = invergent::solve(
        problem,
        { .max_iterations = 0 }
    );

    ASSERT_TRUE(initial.solution_usable) << initial.message;

    EXPECT_EQ(initial.parameters[0], 1.0);
    EXPECT_FALSE(initial.converged);
}

TEST(Inversion, UnderdeterminedProblem) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            return true;
        },
        { 5.0 },
        { .initial = { 0.0, 0.0 } }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.residuals.has_value());

    // Multiple parameter combinations satisfy this problem.
    EXPECT_NEAR(
        result.parameters[0] + result.parameters[1],
        5.0,
        1e-6
    );

    EXPECT_NEAR((*result.residuals)[0], 0.0, 1e-6);
}

TEST(Inversion, RankDeficientProblem) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            y[1] = 2.0 * (p[0] + p[1]);
            return true;
        },
        { 5.0, 10.0 },
        { .initial = { 0.0, 0.0 } }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.residuals.has_value());

    for (double residual : *result.residuals) {
        EXPECT_NEAR(residual, 0.0, 1e-6);
    }
}

TEST(Inversion, IllConditionedProblem) {
    auto result = invergent::solve(
        [](auto p, auto y) {
            y[0] = p[0];
            y[1] = 1e-4 * p[1];
            return true;
        },
        { 2.0, 3e-4 },
        { .initial = { 0.0, 0.0 } },
        {
            .function_tolerance = 1e-14,
            .parameter_tolerance = 1e-14,
            .gradient_tolerance = 1e-15
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(result.parameters[1], 3.0, 1e-6);
}

TEST(Inversion, InvalidParameterRegistration) {
    invergent::Problem problem;

    const double nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        problem.add_parameters({}),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_parameters({ .initial = { nan } }),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_parameters({
            .initial = { 1.0, 2.0 },
            .lower = { 0.0 }
            }),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_parameters({
            .initial = { 1.0 },
            .fixed_indices = { 1 }
            }),
        std::invalid_argument
    );
}

TEST(Inversion, InvalidModelRegistration) {
    invergent::Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    EXPECT_THROW(
        problem.add_model({}, { 3.0 }, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_model({ id }, {}, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_model({ id + 1 }, { 3.0 }, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_model({ id, id }, { 3.0 }, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_model(
            { id },
            { std::numeric_limits<double>::infinity() },
            model
        ),
        std::invalid_argument
    );
}

TEST(Inversion, EmptyProblem) {
    invergent::Problem problem;

    EXPECT_THROW(
        (void)invergent::solve(problem),
        std::invalid_argument
    );
}

TEST(Inversion, InvalidSolverConfiguration) {
    auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
        };

    EXPECT_THROW(
        (void)invergent::solve(
            model,
            { 3.0 },
            { .initial = { 1.0 } },
            { .max_iterations = -1 }
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        (void)invergent::solve(
            model,
            { 3.0 },
            { .initial = { 1.0 } },
            { .num_threads = 0 }
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        (void)invergent::solve(
            model,
            { 3.0 },
            { .initial = { 1.0 } },
            { .target_tolerances = { 1e-6, 1e-6 } }
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        (void)invergent::solve(
            model,
            { 3.0 },
            { .initial = { 1.0 } },
            { .target_tolerances = { -1.0 } }
        ),
        std::invalid_argument
    );
}

TEST(Inversion, ModelEvaluationFailure) {
    auto result = invergent::solve(
        [](auto, auto) {
            return false;
        },
        { 3.0 },
        { .initial = { 1.0 } }
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.converged);

    EXPECT_FALSE(result.predicted.has_value());
    EXPECT_FALSE(result.residuals.has_value());
    EXPECT_FALSE(result.target_met.has_value());

    EXPECT_FALSE(result.message.empty());
}

TEST(Inversion, NonFiniteModelOutput) {
    auto result = invergent::solve<invergent::Diff::Numeric>(
        [](std::span<const double>, std::span<double> y) {
            y[0] = std::numeric_limits<double>::quiet_NaN();
            return true;
        },
        { 3.0 },
        { .initial = { 1.0 } }
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.predicted.has_value());
    EXPECT_FALSE(result.residuals.has_value());
    EXPECT_FALSE(result.target_met.has_value());
}

TEST(Inversion, FinalEvaluationFailure) {
    for (const bool nonfinite : { false, true }) {
        SCOPED_TRACE(nonfinite);

        int evaluations = 0;

        auto result = invergent::solve<invergent::Diff::Numeric>(
            [&](std::span<const double> p, std::span<double> y) {
                // Inject a failure after the fixed-cost evaluation.
                if (++evaluations == 1) {
                    y[0] = p[0];
                    return true;
                }

                if (nonfinite) {
                    y[0] = std::numeric_limits<double>::quiet_NaN();
                    return true;
                }

                return false;
            },
            { 3.0 },
            {
                .initial = { 3.0 },
                .fixed_indices = { 0 }
            },
            {
                .target_tolerances = { 1e-6 }
            }
        );

        EXPECT_TRUE(result.solution_usable) << result.message;
        EXPECT_FALSE(result.predicted.has_value());
        EXPECT_FALSE(result.residuals.has_value());
        EXPECT_FALSE(result.target_met.has_value());
        EXPECT_FALSE(result.evaluation_message.empty());
    }
}

TEST(Inversion, FinalEvaluationPreservesException) {
    int evaluations = 0;

    auto model = [&](auto p, auto y) {
        if (++evaluations > 1) {
            throw std::logic_error("Final evaluation failed.");
        }

        y[0] = p[0];
        return true;
        };

    EXPECT_THROW(
        (void)invergent::solve(
            model,
            { 3.0 },
            {
                .initial = { 3.0 },
                .fixed_indices = { 0 }
            }
        ),
        std::logic_error
    );
}

TEST(Inversion, CudaBackendUnavailable) {
    const auto status = invergent::cuda_status();

    #ifdef INVERGENT_ENABLE_CUDA
    EXPECT_TRUE(status.build_enabled);
    #else
    EXPECT_FALSE(status.build_enabled);
    #endif

    EXPECT_FALSE(status.available());
    EXPECT_FALSE(status.error.empty());

    auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
        };

    const invergent::LinearSolver solvers[] = {
        invergent::LinearSolver::DenseQR,
        invergent::LinearSolver::SparseNormalCholesky
    };

    for (const auto solver : solvers) {
        SCOPED_TRACE(static_cast<int>(solver));

        invergent::SolverOptions options{
            .linear_solver = solver,
            .backend = invergent::Backend::CPU
        };

        // CPU execution must remain available without a CUDA device.
        const auto cpu = invergent::solve(
            model,
            { 3.0 },
            { .initial = { 0.0 } },
            options
        );

        ASSERT_TRUE(cpu.solution_usable) << cpu.message;
        EXPECT_NEAR(cpu.parameters[0], 3.0, 1e-6);

        options.backend = invergent::Backend::CUDA;

#ifdef INVERGENT_ENABLE_CUDA
        EXPECT_THROW(
            (void)invergent::solve(
                model,
                { 3.0 },
                { .initial = { 0.0 } },
                options
            ),
            std::runtime_error
        );
#else
        EXPECT_THROW(
            (void)invergent::solve(
                model,
                { 3.0 },
                { .initial = { 0.0 } },
                options
            ),
            std::invalid_argument
        );
#endif
    }
}

#ifdef INVERGENT_ENABLE_CUDA

TEST(Inversion, CudaDenseQR) {
    auto model = [](auto p, auto y) {
        y[0] = p[0] * p[0] + p[1] * p[1];
        y[1] = p[0] - p[1];
        return true;
        };

    const invergent::Parameters parameters{
        .initial = { 1.0, 1.0 },
        .lower = { 0.0, 0.0 }
    };

    invergent::SolverOptions options{
        .linear_solver = invergent::LinearSolver::DenseQR,
        .function_tolerance = 1e-12,
        .parameter_tolerance = 1e-12,
        .gradient_tolerance = 1e-12,
        .target_tolerances = { 1e-6, 1e-6 }
    };

    const auto cpu = invergent::solve(
        model, { 25.0, 1.0 }, parameters, options
    );

    options.backend = invergent::Backend::CUDA;

    const auto gpu = invergent::solve(
        model, { 25.0, 1.0 }, parameters, options
    );

    ASSERT_TRUE(cpu.solution_usable) << cpu.message;
    ASSERT_TRUE(gpu.solution_usable) << gpu.message;

    ASSERT_TRUE(gpu.target_met.has_value());
    EXPECT_TRUE(*gpu.target_met);

    EXPECT_NEAR(gpu.parameters[0], 4.0, 1e-6);
    EXPECT_NEAR(gpu.parameters[1], 3.0, 1e-6);

    EXPECT_NEAR(gpu.parameters[0], cpu.parameters[0], 1e-6);
    EXPECT_NEAR(gpu.parameters[1], cpu.parameters[1], 1e-6);

    ASSERT_TRUE(cpu.final_cost.has_value());
    ASSERT_TRUE(gpu.final_cost.has_value());

    EXPECT_NEAR(*gpu.final_cost, *cpu.final_cost, 1e-10);

    EXPECT_EQ(cpu.requested_backend, invergent::Backend::CPU);
    EXPECT_EQ(gpu.requested_backend, invergent::Backend::CUDA);

    ASSERT_TRUE(cpu.linear_algebra_library.has_value());
    ASSERT_TRUE(gpu.linear_algebra_library.has_value());
    ASSERT_TRUE(gpu.linear_solver_used.has_value());
    ASSERT_TRUE(gpu.num_linear_solves.has_value());

    EXPECT_EQ(*cpu.linear_algebra_library, "EIGEN");
    EXPECT_EQ(*gpu.linear_algebra_library, "CUDA");
    EXPECT_EQ(*gpu.linear_solver_used, "DENSE_QR");
    EXPECT_GT(*gpu.num_linear_solves, 0);
}

TEST(Inversion, CudaSparseNormalCholesky) {
    invergent::Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 1.0 }
        });

    const auto b = problem.add_parameters({
        .initial = { 2.0 }
        });

    problem.add_model(
        { a, b },
        { 5.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] + p[1][0];
            return true;
        }
    );

    problem.add_model(
        { b },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    invergent::SolverOptions options{
        .linear_solver =
            invergent::LinearSolver::SparseNormalCholesky,
        .function_tolerance = 1e-12,
        .parameter_tolerance = 1e-12,
        .gradient_tolerance = 1e-12,
        .target_tolerances = { 1e-6, 1e-6 }
    };

    const auto cpu = invergent::solve(problem, options);

    options.backend = invergent::Backend::CUDA;

    const auto gpu = invergent::solve(problem, options);

    ASSERT_TRUE(cpu.solution_usable) << cpu.message;
    ASSERT_TRUE(gpu.solution_usable) << gpu.message;

    ASSERT_TRUE(gpu.target_met.has_value());
    EXPECT_TRUE(*gpu.target_met);

    EXPECT_NEAR(gpu.parameter_block(a)[0], 2.0, 1e-6);
    EXPECT_NEAR(gpu.parameter_block(b)[0], 3.0, 1e-6);

    EXPECT_NEAR(
        gpu.parameter_block(a)[0],
        cpu.parameter_block(a)[0],
        1e-6
    );

    EXPECT_NEAR(
        gpu.parameter_block(b)[0],
        cpu.parameter_block(b)[0],
        1e-6
    );

    ASSERT_TRUE(cpu.final_cost.has_value());
    ASSERT_TRUE(gpu.final_cost.has_value());

    EXPECT_NEAR(*gpu.final_cost, *cpu.final_cost, 1e-10);
    EXPECT_EQ(cpu.requested_backend, invergent::Backend::CPU);
    EXPECT_EQ(gpu.requested_backend, invergent::Backend::CUDA);

    ASSERT_TRUE(cpu.linear_algebra_library.has_value());
    ASSERT_TRUE(gpu.linear_algebra_library.has_value());
    ASSERT_TRUE(gpu.linear_solver_used.has_value());
    ASSERT_TRUE(gpu.num_linear_solves.has_value());

    EXPECT_EQ(*cpu.linear_algebra_library, "EIGEN_SPARSE");
    EXPECT_EQ(*gpu.linear_algebra_library, "CUDA_SPARSE");
    EXPECT_EQ(*gpu.linear_solver_used, "SPARSE_NORMAL_CHOLESKY");
    EXPECT_GT(*gpu.num_linear_solves, 0);
}

#endif

TEST(Inversion, CudaCapabilities) {
    const auto status = invergent::cuda_status();

#ifdef INVERGENT_ENABLE_CUDA
    EXPECT_TRUE(status.build_enabled);
    ASSERT_TRUE(status.available()) << status.error;
    ASSERT_TRUE(status.device_count.has_value());
    EXPECT_GT(*status.device_count, 0);
    EXPECT_TRUE(status.error.empty());
#else
    EXPECT_FALSE(status.build_enabled);
    EXPECT_FALSE(status.available());
    EXPECT_FALSE(status.device_count.has_value());
    EXPECT_FALSE(status.error.empty());
#endif
}

TEST(Inversion, NoLinearSolverExecution) {
    const invergent::Backend backends[] = {
        invergent::Backend::CPU,
#ifdef INVERGENT_ENABLE_CUDA
        invergent::Backend::CUDA,
#endif
    };

    for (const auto backend : backends) {
        SCOPED_TRACE(static_cast<int>(backend));

        const auto result = invergent::solve(
            [](auto p, auto y) {
                y[0] = p[0];
                return true;
            },
            { 3.0 },
            {
                .initial = { 3.0 },
                .fixed_indices = { 0 }
            },
            {
                .backend = backend
            }
        );

        ASSERT_TRUE(result.solution_usable) << result.message;

        EXPECT_EQ(result.requested_backend, backend);
        EXPECT_FALSE(result.linear_solver_used.has_value());
        EXPECT_FALSE(result.linear_algebra_library.has_value());

        if (result.num_linear_solves.has_value()) {
            EXPECT_EQ(*result.num_linear_solves, 0);
        }
    }
}

#ifdef INVERGENT_ENABLE_CUDA

TEST(Inversion, CudaNumericConstraints) {
    const invergent::LinearSolver solvers[] = {
        invergent::LinearSolver::DenseQR,
        invergent::LinearSolver::SparseNormalCholesky
    };

    for (const auto solver : solvers) {
        SCOPED_TRACE(static_cast<int>(solver));

        const auto result =
            invergent::solve<invergent::Diff::Numeric>(
                [](std::span<const double> p,
                    std::span<double> y) {
                        y[0] = p[0] + p[1];
                        return true;
                },
                { 5.0 },
                {
                    .initial = { 0.0, 2.0 },
                    .upper = { 1.0, 2.0 },
                    .fixed_indices = { 1 }
                },
                {
                    .linear_solver = solver,
                    .target_tolerances = { 1e-6 },
                    .backend = invergent::Backend::CUDA
                }
            );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.target_met.has_value());
        ASSERT_TRUE(result.final_cost.has_value());

        EXPECT_NEAR(result.parameters[0], 1.0, 1e-6);
        EXPECT_DOUBLE_EQ(result.parameters[1], 2.0);

        EXPECT_NEAR(*result.final_cost, 2.0, 1e-6);
        EXPECT_FALSE(*result.target_met);
    }
}

TEST(Inversion, CudaPreservesModelException) {
    const invergent::LinearSolver solvers[] = {
        invergent::LinearSolver::DenseQR,
        invergent::LinearSolver::SparseNormalCholesky
    };

    for (const auto solver : solvers) {
        SCOPED_TRACE(static_cast<int>(solver));

        auto model = [](auto, auto) -> bool {
            throw std::logic_error("Model evaluation failed.");
            };

        try {
            (void)invergent::solve(
                model,
                { 3.0 },
                { .initial = { 1.0 } },
                {
                    .linear_solver = solver,
                    .backend = invergent::Backend::CUDA
                }
            );

            FAIL() << "The original exception was not propagated.";
        }
        catch (const std::logic_error& error) {
            EXPECT_STREQ(error.what(), "Model evaluation failed.");
        }
    }
}

#endif

TEST(Inversion, SolverTimingDiagnostics) {
    const invergent::Backend backends[] = {
        invergent::Backend::CPU,
#ifdef INVERGENT_ENABLE_CUDA
        invergent::Backend::CUDA,
#endif
    };

    const invergent::LinearSolver solvers[] = {
        invergent::LinearSolver::DenseQR,
        invergent::LinearSolver::SparseNormalCholesky
    };

    for (const auto backend : backends) {
        SCOPED_TRACE(static_cast<int>(backend));

        for (const auto solver : solvers) {
            SCOPED_TRACE(static_cast<int>(solver));

            const auto result = invergent::solve(
                [](auto p, auto y) {
                    y[0] = p[0] * p[0];
                    return true;
                },
                { 9.0 },
                { .initial = { 1.0 } },
                {
                    .linear_solver = solver,
                    .backend = backend
                }
            );

            ASSERT_TRUE(result.solution_usable) << result.message;

            ASSERT_TRUE(result.total_solver_time.has_value());
            ASSERT_TRUE(result.linear_solver_time.has_value());
            ASSERT_TRUE(result.residual_evaluation_time.has_value());
            ASSERT_TRUE(result.jacobian_evaluation_time.has_value());
            ASSERT_TRUE(result.num_iterations.has_value());
            ASSERT_TRUE(result.num_linear_solves.has_value());

            EXPECT_GE(*result.total_solver_time, 0.0);
            EXPECT_GE(*result.linear_solver_time, 0.0);
            EXPECT_GE(*result.residual_evaluation_time, 0.0);
            EXPECT_GE(*result.jacobian_evaluation_time, 0.0);

            EXPECT_GT(*result.num_iterations, 0);
            EXPECT_GT(*result.num_linear_solves, 0);
            EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
        }
    }
}

TEST(Inversion, WeightedObservations) {
    auto result = invergent::solve<invergent::Diff::Numeric>(
        [](std::span<const double> p, std::span<double> y) {
            y[0] = p[0];
            y[1] = p[0];
            y[2] = p[0];
            return true;
        },
        { 0.0, 10.0, 100.0 },
        { .initial = { 1.0 } },
        {
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12,
            .target_tolerances = { 8.0, 3.0, 1.0 }
        },
        {
            .weights = { 1.0, 3.0, 0.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.predicted.has_value());
    ASSERT_TRUE(result.residuals.has_value());
    ASSERT_TRUE(result.final_cost.has_value());
    ASSERT_TRUE(result.target_met.has_value());

    EXPECT_NEAR(result.parameters[0], 7.5, 1e-6);
    EXPECT_NEAR(*result.final_cost, 37.5, 1e-8);

    ASSERT_EQ(result.predicted->size(), 3);
    ASSERT_EQ(result.residuals->size(), 3);

    EXPECT_NEAR((*result.residuals)[0], 7.5, 1e-6);
    EXPECT_NEAR((*result.residuals)[1], -2.5, 1e-6);
    EXPECT_NEAR((*result.residuals)[2], -92.5, 1e-6);

    EXPECT_FALSE(*result.target_met);
}

TEST(Inversion, ExtendedObjective) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 0.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    problem.add_model(
        { id },
        { 0.0 },
        model,
        { .weights = { 1.0 } }
    );

    problem.add_model(
        { id },
        { 10.0 },
        model,
        { .weights = { 3.0 } }
    );

    problem.add_model(
        { id },
        { 100.0 },
        model,
        {
            .weights = { 4.0 },
            .loss = RobustLoss{ Loss::Huber, 1.0 }
        }
    );

    problem.add_regularization(
        { id },
        { 0.0 },
        model,
        { .weights = { 2.0 } }
    );

    const Backend backends[] = {
        Backend::CPU,
#ifdef INVERGENT_ENABLE_CUDA
        Backend::CUDA,
#endif
    };

    const LinearSolver solvers[] = {
        LinearSolver::DenseQR,
        LinearSolver::SparseNormalCholesky
    };

    const double expected = 16.0 / 3.0;

    const double expected_cost =
        0.5 * (
            expected * expected +
            3.0 * std::pow(expected - 10.0, 2) +
            2.0 * expected * expected
            ) +
        2.0 * std::abs(expected - 100.0) - 0.5;

    for (const auto backend : backends) {
        SCOPED_TRACE(static_cast<int>(backend));

        for (const auto solver : solvers) {
            SCOPED_TRACE(static_cast<int>(solver));

            const auto result = solve(
                problem,
                {
                    .linear_solver = solver,
                    .function_tolerance = 1e-14,
                    .parameter_tolerance = 1e-12,
                    .gradient_tolerance = 1e-12,
                    .target_tolerances = { 6.0, 6.0, 95.0 },
                    .backend = backend
                }
            );

            ASSERT_TRUE(result.solution_usable) << result.message;
            ASSERT_TRUE(result.final_cost.has_value());
            ASSERT_TRUE(result.predicted.has_value());
            ASSERT_TRUE(result.residuals.has_value());
            ASSERT_TRUE(result.target_met.has_value());

            EXPECT_NEAR(result.parameter_block(id)[0], expected, 1e-6);
            EXPECT_NEAR(*result.final_cost, expected_cost, 1e-8);

            ASSERT_EQ(result.predicted->size(), 3);
            ASSERT_EQ(result.residuals->size(), 3);

            EXPECT_NEAR((*result.residuals)[0], expected, 1e-6);
            EXPECT_NEAR((*result.residuals)[1], expected - 10.0, 1e-6);
            EXPECT_NEAR((*result.residuals)[2], expected - 100.0, 1e-6);

            EXPECT_TRUE(*result.target_met);
        }
    }
}

TEST(Inversion, RobustLossBlockCost) {
    using namespace invergent;

    struct TestCase {
        Loss loss;
        double expected_cost;
    };

    const TestCase cases[] = {
        {
            Loss::Huber,
            8.0
        },
        {
            Loss::SoftL1,
            4.0 * (std::sqrt(1.0 + 25.0 / 4.0) - 1.0)
        },
        {
            Loss::Cauchy,
            2.0 * std::log1p(25.0 / 4.0)
        },
        {
            Loss::Tukey,
            4.0 / 6.0
        }
    };

    for (const auto& test : cases) {
        SCOPED_TRACE(static_cast<int>(test.loss));

        const auto result = solve(
            [](auto p, auto y) {
                y[0] = p[0];
                y[1] = p[1];
                return true;
            },
            { 0.0, 0.0 },
            {
                .initial = { 3.0, 4.0 },
                .fixed_indices = { 0, 1 }
            },
            {},
            {
                .loss = RobustLoss{ test.loss, 2.0 }
            }
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.final_cost.has_value());
        ASSERT_TRUE(result.residuals.has_value());

        EXPECT_NEAR(*result.final_cost, test.expected_cost, 1e-12);

        EXPECT_DOUBLE_EQ((*result.residuals)[0], 3.0);
        EXPECT_DOUBLE_EQ((*result.residuals)[1], 4.0);
    }
}

TEST(Inversion, RegularizationSharedBlocks) {
    using namespace invergent;

    Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 0.0 }
        });

    const auto b = problem.add_parameters({
        .initial = { 4.0 }
        });

    auto observation = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    problem.add_model({ a }, { 0.0 }, observation);
    problem.add_model({ b }, { 4.0 }, observation);

    problem.add_regularization(
        { a, b },
        { 0.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] - p[1][0];
            return true;
        }
    );

    const auto result = solve(
        problem,
        {
            .linear_solver = LinearSolver::SparseNormalCholesky,
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost.has_value());
    ASSERT_TRUE(result.residuals.has_value());

    EXPECT_NEAR(result.parameter_block(a)[0], 4.0 / 3.0, 1e-6);
    EXPECT_NEAR(result.parameter_block(b)[0], 8.0 / 3.0, 1e-6);

    EXPECT_NEAR(*result.final_cost, 8.0 / 3.0, 1e-8);

    EXPECT_EQ(result.residuals->size(), 2);
}

TEST(Inversion, InvalidObservationWeights) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    const std::vector<std::vector<double>> invalid_weights{
        { 1.0, 2.0 },
        { -1.0 },
        { std::numeric_limits<double>::infinity() },
        { std::numeric_limits<double>::quiet_NaN() }
    };

    for (const auto& weights : invalid_weights) {
        EXPECT_THROW(
            problem.add_model(
                { id },
                { 3.0 },
                model,
                { .weights = weights }
            ),
            std::invalid_argument
        );
    }
}

TEST(Inversion, InvalidRobustLoss) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    const RobustLoss invalid_losses[] = {
        { Loss::Huber, 0.0 },
        { Loss::Huber, -1.0 },
        { Loss::Huber, std::numeric_limits<double>::infinity() },
        { Loss::Huber, std::numeric_limits<double>::quiet_NaN() },
        { Loss::Cauchy, std::numeric_limits<double>::min() },
        { static_cast<Loss>(999), 1.0 }
    };

    for (const auto& loss : invalid_losses) {
        EXPECT_THROW(
            problem.add_model(
                { id },
                { 3.0 },
                model,
                { .loss = loss }
            ),
            std::invalid_argument
        );
    }
}

TEST(Inversion, RegularizationValidation) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
        };

    EXPECT_THROW(
        problem.add_regularization({ id }, {}, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_regularization({ id + 1 }, { 0.0 }, model),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_regularization(
            { id },
            { 0.0 },
            model,
            { .weights = { -1.0 } }
        ),
        std::invalid_argument
    );

    problem.add_regularization({ id }, { 0.0 }, model);

    // Regularization alone does not define an observation problem.
    EXPECT_THROW(
        (void)solve(problem),
        std::invalid_argument
    );
}

TEST(Inversion, RegularizationPreservesException) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    problem.add_regularization(
        { id },
        { 0.0 },
        [](auto const* const*, auto) -> bool {
            throw std::logic_error("Regularization failed.");
        }
    );

    EXPECT_THROW(
        (void)solve(problem),
        std::logic_error
    );
}

TEST(Inversion, AnalyticalDifferentiation) {
    using namespace invergent;

    const Backend backends[] = {
        Backend::CPU,
#ifdef INVERGENT_ENABLE_CUDA
        Backend::CUDA,
#endif
    };

    const LinearSolver solvers[] = {
        LinearSolver::DenseQR,
        LinearSolver::SparseNormalCholesky
    };

    for (const auto backend : backends) {
        SCOPED_TRACE(static_cast<int>(backend));

        for (const auto solver : solvers) {
            SCOPED_TRACE(static_cast<int>(solver));

            const auto result = solve<Diff::Analytical>(
                [](std::span<const double> p,
                    std::span<double> y,
                    std::span<double> jacobian) {
                        y[0] = p[0] * p[0] + p[1];
                        y[1] = p[0] - p[1];

                        if (!jacobian.empty()) {
                            jacobian[0] = 2.0 * p[0];
                            jacobian[1] = 1.0;
                            jacobian[2] = 1.0;
                            jacobian[3] = -1.0;
                        }

                        return true;
                },
                { 19.0, 1.0 },
                {
                    .initial = { 1.0, 1.0 },
                    .lower = { 0.0, 0.0 }
                },
                {
                    .linear_solver = solver,
                    .function_tolerance = 1e-12,
                    .parameter_tolerance = 1e-12,
                    .gradient_tolerance = 1e-12,
                    .target_tolerances = { 1e-6, 1e-6 },
                    .backend = backend
                }
            );

            ASSERT_TRUE(result.solution_usable) << result.message;
            ASSERT_TRUE(result.target_met.has_value());
            ASSERT_EQ(result.parameters.size(), 2);

            EXPECT_TRUE(*result.target_met);
            EXPECT_NEAR(result.parameters[0], 4.0, 1e-6);
            EXPECT_NEAR(result.parameters[1], 3.0, 1e-6);
        }
    }
}

TEST(Inversion, AnalyticalExtendedObjective) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 0.0 }
        });

    problem.add_model<Diff::Numeric>(
        { id },
        { 0.0 },
        [](const double* const* p, std::span<double> y) {
            y[0] = p[0][0];
            return true;
        },
        { .weights = { 1.0 } }
    );

    problem.add_model<Diff::Automatic>(
        { id },
        { 10.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        },
        { .weights = { 3.0 } }
    );

    auto analytical = [](
        const double* const* p,
        std::span<double> y,
        std::span<const std::span<double>> jacobians
        ) {
            y[0] = p[0][0];

            if (!jacobians.empty() && !jacobians[0].empty()) {
                jacobians[0][0] = 1.0;
            }

            return true;
        };

    problem.add_model<Diff::Analytical>(
        { id },
        { 100.0 },
        analytical,
        {
            .weights = { 4.0 },
            .loss = RobustLoss{ Loss::Huber, 1.0 }
        }
    );

    problem.add_regularization<Diff::Analytical>(
        { id },
        { 0.0 },
        analytical,
        { .weights = { 2.0 } }
    );

    const Backend backends[] = {
        Backend::CPU,
#ifdef INVERGENT_ENABLE_CUDA
        Backend::CUDA,
#endif
    };

    const LinearSolver solvers[] = {
        LinearSolver::DenseQR,
        LinearSolver::SparseNormalCholesky
    };

    const double expected = 16.0 / 3.0;

    const double expected_cost =
        0.5 * (
            expected * expected +
            3.0 * std::pow(expected - 10.0, 2) +
            2.0 * expected * expected
            ) +
        2.0 * std::abs(expected - 100.0) - 0.5;

    for (const auto backend : backends) {
        SCOPED_TRACE(static_cast<int>(backend));

        for (const auto solver : solvers) {
            SCOPED_TRACE(static_cast<int>(solver));

            const auto result = solve(
                problem,
                {
                    .linear_solver = solver,
                    .function_tolerance = 1e-14,
                    .parameter_tolerance = 1e-12,
                    .gradient_tolerance = 1e-12,
                    .target_tolerances = { 6.0, 6.0, 95.0 },
                    .backend = backend
                }
            );

            ASSERT_TRUE(result.solution_usable) << result.message;
            ASSERT_TRUE(result.final_cost.has_value());
            ASSERT_TRUE(result.residuals.has_value());
            ASSERT_TRUE(result.target_met.has_value());

            EXPECT_NEAR(result.parameter_block(id)[0], expected, 1e-6);
            EXPECT_NEAR(*result.final_cost, expected_cost, 1e-8);

            ASSERT_EQ(result.residuals->size(), 3);

            EXPECT_NEAR((*result.residuals)[0], expected, 1e-6);
            EXPECT_NEAR((*result.residuals)[1], expected - 10.0, 1e-6);
            EXPECT_NEAR((*result.residuals)[2], expected - 100.0, 1e-6);

            EXPECT_TRUE(*result.target_met);
        }
    }
}

TEST(Inversion, AnalyticalStructuredJacobian) {
    using namespace invergent;

    Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 1.0, 2.0 },
        .fixed_indices = { 1 }
        });

    const auto b = problem.add_parameters({
        .initial = { 1.0 }
        });

    const auto c = problem.add_parameters({
        .initial = { 3.0 },
        .fixed_indices = { 0 }
        });

    problem.add_model<Diff::Analytical>(
        { a, b, c },
        { 16.0, 4.0 },
        [](const double* const* p,
            std::span<double> y,
            std::span<const std::span<double>> jacobians) {
                y[0] =
                    p[0][0] + 2.0 * p[0][1] +
                    p[1][0] + p[2][0];

                y[1] =
                    2.0 * p[0][0] - p[0][1] -
                    p[1][0] + p[2][0];

                if (!jacobians.empty()) {
                    if (jacobians.size() != 3 ||
                        !jacobians[2].empty()) {
                        return false;
                    }

                    if (!jacobians[0].empty()) {
                        auto jacobian = jacobians[0];

                        if (jacobian.size() != 4) {
                            return false;
                        }

                        jacobian[0] = 1.0;
                        jacobian[1] = 2.0;
                        jacobian[2] = 2.0;
                        jacobian[3] = -1.0;
                    }

                    if (!jacobians[1].empty()) {
                        auto jacobian = jacobians[1];

                        if (jacobian.size() != 2) {
                            return false;
                        }

                        jacobian[0] = 1.0;
                        jacobian[1] = -1.0;
                    }
                }

                return true;
        }
    );

    const auto result = solve(
        problem,
        {
            .linear_solver = LinearSolver::SparseNormalCholesky,
            .function_tolerance = 1e-12,
            .parameter_tolerance = 1e-12,
            .gradient_tolerance = 1e-12
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameter_block(a)[0], 4.0, 1e-6);
    EXPECT_DOUBLE_EQ(result.parameter_block(a)[1], 2.0);

    EXPECT_NEAR(result.parameter_block(b)[0], 5.0, 1e-6);
    EXPECT_DOUBLE_EQ(result.parameter_block(c)[0], 3.0);
}

TEST(Inversion, AnalyticalAllParametersFixed) {
    using namespace invergent;

    const auto result = solve<Diff::Analytical>(
        [](auto p, auto y, auto jacobian) {
            EXPECT_TRUE(jacobian.empty());

            y[0] = p[0] * p[0];

            return true;
        },
        { 9.0 },
        {
            .initial = { 3.0 },
            .fixed_indices = { 0 }
        },
        {
            .target_tolerances = { 1e-6 }
        }
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost.has_value());
    ASSERT_TRUE(result.target_met.has_value());

    EXPECT_DOUBLE_EQ(result.parameters[0], 3.0);
    EXPECT_DOUBLE_EQ(*result.final_cost, 0.0);
    EXPECT_TRUE(*result.target_met);
}

TEST(Inversion, AnalyticalEvaluationFailure) {
    using namespace invergent;

    const auto result = solve<Diff::Analytical>(
        [](auto p, auto y, auto jacobian) {
            y[0] = p[0];

            if (!jacobian.empty()) {
                return false;
            }

            return true;
        },
        { 3.0 },
        { .initial = { 1.0 } }
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.predicted.has_value());
    EXPECT_FALSE(result.residuals.has_value());
}

TEST(Inversion, AnalyticalPreservesException) {
    using namespace invergent;

    auto model = [](auto p, auto y, auto jacobian) -> bool {
        y[0] = p[0];

        if (!jacobian.empty()) {
            throw std::logic_error(
                "Analytical Jacobian evaluation failed."
            );
        }

        return true;
        };

    EXPECT_THROW(
        (void)solve<Diff::Analytical>(
            model,
            { 3.0 },
            { .initial = { 1.0 } }
        ),
        std::logic_error
    );
}

TEST(Inversion, AnalyticalIncompleteJacobian) {
    using namespace invergent;

    const auto result = solve<Diff::Analytical>(
        [](auto p, auto y, auto jacobian) {
            y[0] = p[0];
            y[1] = p[0];

            if (!jacobian.empty()) {
                jacobian[0] = 1.0;

                // Intentionally leave the second element unwritten.
            }

            return true;
        },
        { 3.0, 0.0 },
        { .initial = { 1.0 } },
        {},
        { .weights = { 1.0, 0.0 } }
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.predicted.has_value());
}

TEST(Inversion, IncompleteWeightedModelOutput) {
    using namespace invergent;

    auto model = [](auto p, auto y) {
        y[0] = p[0];

        // Intentionally leave the second output unwritten.

        return true;
        };

    const auto automatic = solve<Diff::Automatic>(
        model,
        { 3.0, 0.0 },
        { .initial = { 1.0 } },
        {},
        { .weights = { 1.0, 0.0 } }
    );

    const auto numeric = solve<Diff::Numeric>(
        model,
        { 3.0, 0.0 },
        { .initial = { 1.0 } },
        {},
        { .weights = { 1.0, 0.0 } }
    );

    EXPECT_FALSE(automatic.solution_usable);
    EXPECT_FALSE(numeric.solution_usable);

    EXPECT_FALSE(automatic.predicted.has_value());
    EXPECT_FALSE(numeric.predicted.has_value());
}

namespace {

    invergent::SolverOptions nlopt_test_options(
        nlopt::algorithm algorithm
    ) {
        invergent::SolverOptions options;

        options.nlopt.emplace(algorithm);
        options.nlopt->max_evaluations = 2000;
        options.nlopt->xtol_rel = 1e-9;

        return options;
    }

}

TEST(Inversion, NloptDerivativeFree) {
    using namespace invergent;

    auto model = [](
        std::span<const double> p,
        std::span<double> y,
        std::span<double> jacobian
        ) {
            if (!jacobian.empty()) {
                throw std::logic_error("Unexpected Jacobian request.");
            }

            y[0] = p[0];

            return true;
        };

    const auto result = solve<Diff::Analytical>(
        model,
        { 3.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 },
            .upper = { 5.0 }
        },
        nlopt_test_options(nlopt::LN_BOBYQA)
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);

    EXPECT_TRUE(result.nlopt_result_code.has_value());
    EXPECT_TRUE(result.num_objective_evaluations.has_value());

    EXPECT_FALSE(result.requested_linear_solver.has_value());
    EXPECT_FALSE(result.linear_solver_used.has_value());
    EXPECT_FALSE(result.num_linear_solves.has_value());
    EXPECT_FALSE(result.num_iterations.has_value());
}

TEST(Inversion, NloptNumericGradient) {
    using namespace invergent;

    auto model = [](std::span<const double> p, std::span<double> y) {
        y[0] = p[0] * p[0];

        return true;
        };

    const auto result = solve<Diff::Numeric>(
        model,
        { 9.0 },
        {
            .initial = { 2.0 },
            .lower = { 0.0 },
            .upper = { 5.0 }
        },
        nlopt_test_options(nlopt::LD_SLSQP)
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
}

TEST(Inversion, NloptMixedObjective) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 0.0 }
        });

    problem.add_model(
        { id },
        { 8.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        },
        {
            .loss = RobustLoss{ Loss::Huber, 1.0 }
        }
    );

    problem.add_model<Diff::Numeric>(
        { id },
        { 0.0 },
        [](const double* const* p, std::span<double> y) {
            y[0] = p[0][0];

            return true;
        },
        {
            .weights = { 2.0 }
        }
    );

    problem.add_regularization<Diff::Analytical>(
        { id },
        { 0.0 },
        [](
            const double* const* p,
            std::span<double> y,
            std::span<const std::span<double>> jacobians
            ) {
                y[0] = p[0][0];

                if (!jacobians.empty() && !jacobians[0].empty()) {
                    jacobians[0][0] = 1.0;
                }

                return true;
        }
    );

    const auto result = solve(
        problem,
        nlopt_test_options(nlopt::LD_SLSQP)
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost.has_value());
    ASSERT_TRUE(result.predicted.has_value());
    ASSERT_TRUE(result.residuals.has_value());

    EXPECT_NEAR(result.parameters[0], 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(*result.final_cost, 22.0 / 3.0, 1e-8);

    ASSERT_EQ(result.predicted->size(), 2);
    ASSERT_EQ(result.residuals->size(), 2);

    EXPECT_NEAR((*result.residuals)[0], 1.0 / 3.0 - 8.0, 1e-6);
    EXPECT_NEAR((*result.residuals)[1], 1.0 / 3.0, 1e-6);
}

TEST(Inversion, NloptGlobalSearch) {
    using namespace invergent;

    auto options = nlopt_test_options(nlopt::GN_DIRECT_L);

    options.nlopt->stop_value = 1e-12;

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = (p[0] + 2.0) * (p[0] - 1.0);

            return true;
        },
        { 0.0 },
        {
            .initial = { 0.0 },
            .lower = { -3.0 },
            .upper = { 3.0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.residuals.has_value());

    // Either root is a valid solution.
    EXPECT_NEAR((*result.residuals)[0], 0.0, 1e-4);
}

TEST(Inversion, NloptSlsqpConstraints) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 0.5, std::sqrt(0.75) },
        .lower = { 0.0, 0.0 },
        .upper = { 2.0, 2.0 }
        });

    problem.add_model(
        { id },
        { 3.0, 0.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            y[1] = p[0][1];

            return true;
        }
    );

    problem.add_equality_constraint(
        { id },
        { 1e-7 },
        [](auto const* const* p, auto y) {
            y[0] =
                p[0][0] * p[0][0] +
                p[0][1] * p[0][1] - 1.0;

            return true;
        }
    );

    problem.add_inequality_constraint<Diff::Analytical>(
        { id },
        { 1e-7 },
        [](
            const double* const* p,
            std::span<double> y,
            std::span<const std::span<double>> jacobians
            ) {
                y[0] = p[0][0] * p[0][0] - 0.36;

                if (!jacobians.empty() && !jacobians[0].empty()) {
                    jacobians[0][0] = 2.0 * p[0][0];
                    jacobians[0][1] = 0.0;
                }

                return true;
        }
    );

    const auto result = solve(
        problem,
        nlopt_test_options(nlopt::LD_SLSQP)
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.constraints_met.has_value());
    ASSERT_TRUE(result.constraint_values.has_value());
    ASSERT_EQ(result.constraint_values->size(), 2);

    EXPECT_TRUE(*result.constraints_met);

    EXPECT_NEAR(result.parameters[0], 0.6, 1e-6);
    EXPECT_NEAR(result.parameters[1], 0.8, 1e-6);

    EXPECT_NEAR((*result.constraint_values)[0], 0.0, 1e-7);
    EXPECT_LE((*result.constraint_values)[1], 1e-7);
}

TEST(Inversion, NloptCobylaConstraints) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 0.25, 0.75 },
        .lower = { 0.0, 0.0 },
        .upper = { 2.0, 2.0 }
        });

    problem.add_model(
        { id },
        { 2.0, 2.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            y[1] = p[0][1];

            return true;
        }
    );

    problem.add_equality_constraint(
        { id },
        { 1e-7 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] + p[0][1] - 1.0;

            return true;
        }
    );

    problem.add_inequality_constraint(
        { id },
        { 1e-7, 1e-7 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] * p[0][0] - 0.16;
            y[1] = -p[0][1];

            return true;
        }
    );

    const auto result = solve(
        problem,
        nlopt_test_options(nlopt::LN_COBYLA)
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.constraints_met.has_value());
    ASSERT_TRUE(result.constraint_values.has_value());

    EXPECT_TRUE(*result.constraints_met);
    EXPECT_EQ(result.constraint_values->size(), 3);

    EXPECT_NEAR(result.parameters[0], 0.4, 1e-5);
    EXPECT_NEAR(result.parameters[1], 0.6, 1e-5);
    ASSERT_EQ(result.constraint_values->size(), 3u);
    EXPECT_NEAR((*result.constraint_values)[0], 0.0, 1e-7);
    EXPECT_NEAR((*result.constraint_values)[1], 0.0, 1e-5);
    EXPECT_NEAR((*result.constraint_values)[2], -0.6, 1e-5);
}

TEST(Inversion, NloptFixedCoordinates) {
    using namespace invergent;

    Problem problem;

    const auto a = problem.add_parameters({
        .initial = { 2.0, 1.0 },
        .fixed_indices = { 0 }
        });

    const auto b = problem.add_parameters({
        .initial = { 5.0 },
        .lower = { 5.0 },
        .upper = { 5.0 }
        });

    const auto c = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model<Diff::Analytical>(
        { c, a, b },
        { 12.0, 1.0 },
        [](
            const double* const* p,
            std::span<double> y,
            std::span<const std::span<double>> jacobians
            ) {
                y[0] = p[0][0] + p[1][1] + p[2][0];
                y[1] = p[1][1] - p[0][0];

                if (!jacobians.empty()) {
                    if (!jacobians[0].empty()) {
                        jacobians[0][0] = 1.0;
                        jacobians[0][1] = -1.0;
                    }

                    if (!jacobians[1].empty()) {
                        jacobians[1][0] = 0.0;
                        jacobians[1][1] = 1.0;
                        jacobians[1][2] = 0.0;
                        jacobians[1][3] = 1.0;
                    }

                    if (!jacobians[2].empty()) {
                        throw std::logic_error(
                            "Unexpected fixed-block Jacobian request."
                        );
                    }
                }

                return true;
        }
    );

    problem.add_inequality_constraint(
        { a, c },
        { 1e-7 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][1] + p[1][0] * p[1][0] - 13.0;

            return true;
        }
    );

    const auto options =
        nlopt_test_options(nlopt::LD_SLSQP);

    const auto first = solve(problem, options);
    const auto second = solve(problem, options);

    ASSERT_TRUE(first.solution_usable) << first.message;
    ASSERT_TRUE(second.solution_usable) << second.message;

    EXPECT_DOUBLE_EQ(first.parameter_block(a)[0], 2.0);
    EXPECT_DOUBLE_EQ(first.parameter_block(b)[0], 5.0);

    EXPECT_NEAR(first.parameter_block(a)[1], 4.0, 1e-5);
    EXPECT_NEAR(first.parameter_block(c)[0], 3.0, 1e-5);

    ASSERT_EQ(first.parameters.size(), second.parameters.size());

    for (std::size_t i = 0; i < first.parameters.size(); ++i) {
        EXPECT_NEAR(
            first.parameters[i],
            second.parameters[i],
            1e-9
        );
    }
}

TEST(Inversion, NloptAllFixedConstraints) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 2.0 },
        .fixed_indices = { 0 }
        });

    problem.add_model(
        { id },
        { 0.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        }
    );

    problem.add_equality_constraint(
        { id },
        { 1e-8 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] - 2.0;

            return true;
        }
    );

    const auto options =
        nlopt_test_options(nlopt::LD_SLSQP);

    const auto feasible = solve(problem, options);

    ASSERT_TRUE(feasible.solution_usable);
    ASSERT_TRUE(feasible.constraints_met.has_value());
    ASSERT_TRUE(feasible.final_cost.has_value());

    EXPECT_TRUE(*feasible.constraints_met);
    EXPECT_DOUBLE_EQ(*feasible.final_cost, 2.0);
    EXPECT_DOUBLE_EQ(feasible.parameters[0], 2.0);

    EXPECT_FALSE(feasible.nlopt_result_code.has_value());
    EXPECT_FALSE(feasible.num_objective_evaluations.has_value());

    problem.add_inequality_constraint(
        { id },
        { 0.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] - 1.0;

            return true;
        }
    );

    const auto infeasible = solve(problem, options);

    ASSERT_TRUE(infeasible.constraints_met.has_value());
    ASSERT_TRUE(infeasible.constraint_values.has_value());

    EXPECT_FALSE(infeasible.solution_usable);
    EXPECT_FALSE(*infeasible.constraints_met);
    EXPECT_DOUBLE_EQ((*infeasible.constraint_values)[1], 1.0);
}

TEST(Inversion, NloptRobustObjectiveConsistency) {
    using namespace invergent;

    for (const auto loss : {
        Loss::Huber,
        Loss::SoftL1,
        Loss::Cauchy,
        Loss::Tukey
        }) {
        Problem problem;

        const auto id = problem.add_parameters({
            .initial = { 2.0 },
            .fixed_indices = { 0 }
            });

        problem.add_model(
            { id },
            { 0.0, 0.0 },
            [](auto const* const* p, auto y) {
                y[0] = p[0][0];
                y[1] = 3.0 * p[0][0];

                return true;
            },
            {
                .weights = { 2.0, 0.0 },
                .loss = RobustLoss{ loss, 3.0 }
            }
        );

        problem.add_regularization(
            { id },
            { 1.0 },
            [](auto const* const* p, auto y) {
                y[0] = p[0][0];

                return true;
            }
        );

        const auto ceres_result = solve(problem);

        const auto nlopt_result = solve(
            problem,
            nlopt_test_options(nlopt::LN_COBYLA)
        );

        ASSERT_TRUE(ceres_result.solution_usable);
        ASSERT_TRUE(nlopt_result.solution_usable);

        ASSERT_TRUE(ceres_result.final_cost.has_value());
        ASSERT_TRUE(nlopt_result.final_cost.has_value());

        EXPECT_NEAR(
            *ceres_result.final_cost,
            *nlopt_result.final_cost,
            1e-12
        );

        EXPECT_EQ(ceres_result.predicted, nlopt_result.predicted);
        EXPECT_EQ(ceres_result.residuals, nlopt_result.residuals);
    }
}

TEST(Inversion, NloptUnsupportedConstraints) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];

        return true;
        };

    problem.add_model({ id }, { 2.0 }, model);

    problem.add_equality_constraint({ id }, { 1e-8 }, model);

    EXPECT_THROW(
        (void)solve(
            problem,
            nlopt_test_options(nlopt::LN_BOBYQA)
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        (void)solve(problem),
        std::invalid_argument
    );
}

TEST(Inversion, NloptMissingStoppingCriterion) {
    using namespace invergent;

    SolverOptions options;

    options.nlopt.emplace(nlopt::LD_SLSQP);

    EXPECT_THROW(
        (void)solve(
            [](auto p, auto y) {
                y[0] = p[0];

                return true;
            },
            { 3.0 },
            { .initial = { 1.0 } },
            options
        ),
        std::invalid_argument
    );
}

TEST(Inversion, NloptInvalidConfiguration) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        }
    );

    auto options = nlopt_test_options(nlopt::LD_SLSQP);

    options.backend = Backend::CUDA;

    EXPECT_THROW(
        (void)solve(problem, options),
        std::invalid_argument
    );

    options.backend = Backend::CPU;
    options.max_iterations = 100;

    EXPECT_THROW(
        (void)solve(problem, options),
        std::invalid_argument
    );

    options.max_iterations.reset();
    options.num_threads = 0;

    EXPECT_THROW(
        (void)solve(problem, options),
        std::invalid_argument
    );
}

TEST(Inversion, NloptObjectiveException) {
    using namespace invergent;

    try {
        (void)solve(
            [](auto, auto) -> bool {
                throw std::domain_error("Original model exception.");
            },
            { 1.0 },
            { .initial = { 0.0 } },
            nlopt_test_options(nlopt::LD_SLSQP)
        );
        FAIL() << "Expected the original objective exception.";
    }
    catch (const std::domain_error& error) {
        EXPECT_STREQ(error.what(), "Original model exception.");
    }
}

TEST(Inversion, NloptConstraintException) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        }
    );

    problem.add_inequality_constraint(
        { id },
        { 1e-8 },
        [](auto const* const*, auto) -> bool {
            throw std::domain_error("Original constraint exception.");
        }
    );

    try {
        (void)solve(problem, nlopt_test_options(nlopt::LN_COBYLA));
        FAIL() << "Expected the original constraint exception.";
    }
    catch (const std::domain_error& error) {
        EXPECT_STREQ(error.what(), "Original constraint exception.");
    }
}

TEST(Inversion, NloptObjectiveFailure) {
    using namespace invergent;

    const auto result = solve(
        [](auto, auto) {
            return false;
        },
        { 1.0 },
        { .initial = { 0.0 } },
        nlopt_test_options(nlopt::LD_SLSQP)
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.predicted.has_value());
    EXPECT_FALSE(result.residuals.has_value());
    EXPECT_FALSE(result.evaluation_message.empty());
}

TEST(Inversion, NloptIncompleteConstraint) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        }
    );

    problem.add_inequality_constraint(
        { id },
        { 1e-8, 1e-8 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] - 2.0;

            // Intentionally leaves the second output unwritten.
            return true;
        }
    );

    const auto result = solve(
        problem,
        nlopt_test_options(nlopt::LN_COBYLA)
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.constraints_met.has_value());
    EXPECT_FALSE(result.evaluation_message.empty());
}

TEST(Inversion, NloptIncompleteConstraintJacobian) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];

            return true;
        }
    );

    problem.add_inequality_constraint<Diff::Analytical>(
        { id },
        { 1e-8 },
        [](
            const double* const* p,
            std::span<double> y,
            std::span<const std::span<double>>
            ) {
                y[0] = p[0][0] - 2.0;

                // Intentionally leaves the requested Jacobian unwritten.
                return true;
        }
    );

    const auto result = solve(
        problem,
        nlopt_test_options(nlopt::LD_SLSQP)
    );

    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.constraints_met.has_value());
    EXPECT_FALSE(result.evaluation_message.empty());
}

TEST(Inversion, NloptEvaluationLimit) {
    using namespace invergent;

    SolverOptions options;

    options.nlopt.emplace(nlopt::LD_SLSQP);
    options.nlopt->max_evaluations = 1;

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];

            return true;
        },
        { 5.0 },
        { .initial = { 0.0 } },
        options
    );

    ASSERT_TRUE(result.nlopt_result_code.has_value());
    ASSERT_TRUE(result.num_objective_evaluations.has_value());

    EXPECT_EQ(
        *result.nlopt_result_code,
        static_cast<int>(nlopt::MAXEVAL_REACHED)
    );

    EXPECT_FALSE(result.converged);
    EXPECT_FALSE(result.num_iterations.has_value());
    EXPECT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost);
    ASSERT_TRUE(result.predicted);
    ASSERT_TRUE(result.residuals);
    ASSERT_EQ(result.parameters.size(), 1u);
    ASSERT_EQ(result.predicted->size(), 1u);
    ASSERT_EQ(result.residuals->size(), 1u);
    EXPECT_DOUBLE_EQ((*result.predicted)[0], result.parameters[0]);
    EXPECT_DOUBLE_EQ((*result.residuals)[0], result.parameters[0] - 5.0);
    EXPECT_DOUBLE_EQ(*result.final_cost,
        0.5 * (*result.residuals)[0] * (*result.residuals)[0]);
}

TEST(Inversion, InvalidNonlinearConstraintRegistration) {
    using namespace invergent;

    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0 }
        });

    auto model = [](auto const* const* p, auto y) {
        y[0] = p[0][0];

        return true;
        };

    EXPECT_THROW(
        problem.add_equality_constraint(
            { id },
            { -1.0 },
            model
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_inequality_constraint(
            { id },
            {},
            model
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_equality_constraint(
            { id },
            { std::numeric_limits<double>::quiet_NaN() },
            model
        ),
        std::invalid_argument
    );

    EXPECT_THROW(
        problem.add_inequality_constraint(
            { id + 1 },
            { 1e-8 },
            model
        ),
        std::invalid_argument
    );
}

TEST(Inversion, NloptUnboundedGlobalSearch) {
    using namespace invergent;

    EXPECT_THROW(
        (void)solve(
            [](auto p, auto y) {
                y[0] = p[0];

                return true;
            },
            { 3.0 },
            { .initial = { 1.0 } },
            nlopt_test_options(nlopt::GN_DIRECT_L)
        ),
        std::invalid_argument
    );
}

TEST(Inversion, ParameterBoundaryValidation) {
    using namespace invergent;

    Problem problem;
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const Parameters invalid[] = {
        { .initial = { inf } },
        { .initial = { -inf } },
        { .initial = { 1.0, 2.0 }, .upper = { 3.0 } },
        { .initial = { 1.0 }, .lower = { nan } },
        { .initial = { 1.0 }, .upper = { nan } },
        { .initial = { 1.0 }, .lower = { 2.0 }, .upper = { 0.0 } },
        { .initial = { 1.0 }, .upper = { 0.0 } }
    };

    for (const auto& parameters : invalid) {
        EXPECT_THROW(problem.add_parameters(parameters), std::invalid_argument);
    }

    EXPECT_EQ(problem.add_parameters({
        .initial = { 1.0 },
        .lower = { -inf },
        .upper = { inf }
    }), 0u);
}

TEST(Inversion, DuplicateAndReorderedFixedCoordinates) {
    using namespace invergent;

    const auto model = [](auto p, auto y) {
        y[0] = p[0] + p[1] + p[2];
        return true;
    };

    for (const bool use_nlopt : { false, true }) {
        SCOPED_TRACE(use_nlopt);
        SolverOptions options;
        if (use_nlopt) {
            options = nlopt_test_options(nlopt::LD_SLSQP);
        }

        const auto result = solve(
            model, { 10.0 },
            {
                .initial = { 2.0, 1.0, 3.0 },
                .lower = { 2.0, 0.0, 0.0 },
                .upper = { 2.0, 10.0, 10.0 },
                .fixed_indices = { 2, 0, 2 }
            },
            options
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_EQ(result.parameters.size(), 3u);
        EXPECT_DOUBLE_EQ(result.parameters[0], 2.0);
        EXPECT_NEAR(result.parameters[1], 5.0, 1e-6);
        EXPECT_DOUBLE_EQ(result.parameters[2], 3.0);
    }
}

TEST(Inversion, UnreferencedParameterBlock) {
    using namespace invergent;
    Problem problem;

    const auto unused = problem.add_parameters({ .initial = { 7.0, 8.0 } });
    const auto used = problem.add_parameters({ .initial = { 1.0 } });
    problem.add_model({ used }, { 3.0 }, [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
    });

    for (const bool use_nlopt : { false, true }) {
        SCOPED_TRACE(use_nlopt);
        SolverOptions options;
        if (use_nlopt) {
            options = nlopt_test_options(nlopt::LD_SLSQP);
        }

        const auto result = solve(problem, options);
        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_EQ(result.parameter_block(unused).size(), 2u);
        ASSERT_EQ(result.parameter_block(used).size(), 1u);
        if (!use_nlopt) {
            EXPECT_DOUBLE_EQ(result.parameter_block(unused)[0], 7.0);
            EXPECT_DOUBLE_EQ(result.parameter_block(unused)[1], 8.0);
        }
        else {
            EXPECT_TRUE(std::isfinite(result.parameter_block(unused)[0]));
            EXPECT_TRUE(std::isfinite(result.parameter_block(unused)[1]));
        }
        EXPECT_NEAR(result.parameter_block(used)[0], 3.0, 1e-6);
    }
}

TEST(Inversion, InvalidExecutionAndTerminationOptions) {
    using namespace invergent;

    const auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
    };
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    const SolverOptions invalid[] = {
        { .backend = static_cast<Backend>(-1) },
        { .linear_solver = static_cast<LinearSolver>(-1) },
        { .target_tolerances = { inf } },
        { .target_tolerances = { nan } }
    };

    for (const auto& options : invalid) {
        EXPECT_THROW(
            (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
            std::invalid_argument
        );
    }

    auto options = nlopt_test_options(nlopt::LD_SLSQP);
    options.nlopt->algorithm = static_cast<nlopt::algorithm>(NLOPT_NUM_ALGORITHMS);
    EXPECT_THROW(
        (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
        std::invalid_argument
    );

    options = nlopt_test_options(nlopt::LD_SLSQP);
    options.nlopt->local_algorithm = static_cast<nlopt::algorithm>(NLOPT_NUM_ALGORITHMS);
    EXPECT_THROW(
        (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
        std::invalid_argument
    );

    for (const double invalid_value : { inf, nan }) {
        std::optional<double> NloptOptions::* fields[] = {
            &NloptOptions::max_time,
            &NloptOptions::stop_value,
            &NloptOptions::ftol_rel,
            &NloptOptions::ftol_abs,
            &NloptOptions::xtol_rel,
            &NloptOptions::xtol_abs
        };

        for (auto field : fields) {
            options = nlopt_test_options(nlopt::LD_SLSQP);
            options.nlopt.value().*field = invalid_value;
            EXPECT_THROW(
                (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
                std::invalid_argument
            );
        }
    }
}

TEST(Inversion, AnalyticalNonFiniteJacobian) {
    using namespace invergent;

    for (const double invalid : {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()
    }) {
        const auto result = solve<Diff::Analytical>(
            [invalid](auto p, auto y, auto jacobian) {
                y[0] = p[0];
                if (!jacobian.empty()) {
                    jacobian[0] = invalid;
                }
                return true;
            },
            { 3.0 }, { .initial = { 1.0 } }
        );

        EXPECT_FALSE(result.solution_usable);
        EXPECT_FALSE(result.predicted);
        EXPECT_FALSE(result.residuals);
        EXPECT_FALSE(result.message.empty());
    }
}

TEST(Inversion, ProblemCallableOwnership) {
    using namespace invergent;

    Problem copied = [] {
        Problem original;
        const auto id = original.add_parameters({ .initial = { 1.0 } });

        original.add_model({ id }, { 6.0 },
            [scale = std::make_unique<double>(2.0)](auto const* const* p, auto y) {
                y[0] = *scale * p[0][0];
                return true;
            });

        Problem copy = original;
        return copy;
    }();

    Problem moved = std::move(copied);
    const auto result = solve(moved);
    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_EQ(result.parameters.size(), 1u);
    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);

    const auto initial = solve(moved, { .max_iterations = 0 });
    ASSERT_TRUE(initial.solution_usable) << initial.message;
    EXPECT_DOUBLE_EQ(initial.parameters[0], 1.0);
}

TEST(Inversion, MultithreadedEvaluationAndException) {
    using namespace invergent;

    Problem problem;
    const auto id = problem.add_parameters({ .initial = { 0.0 } });
    for (const double target : { 1.0, 2.0, 3.0, 4.0 }) {
        problem.add_model({ id }, { target }, [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        });
    }

    const SolverOptions options{ .num_threads = 4, .function_tolerance = 1e-12 };
    const auto result = solve(problem, options);
    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.final_cost);
    EXPECT_NEAR(result.parameters[0], 2.5, 1e-6);
    EXPECT_NEAR(*result.final_cost, 2.5, 1e-10);

    problem.add_model({ id }, { 0.0 }, [](auto const* const*, auto) -> bool {
        throw std::domain_error("Concurrent model failure.");
    });

    try {
        (void)solve(problem, options);
        FAIL() << "Expected the original callback exception.";
    }
    catch (const std::domain_error& error) {
        EXPECT_STREQ(error.what(), "Concurrent model failure.");
    }
}

TEST(Inversion, NloptSubsidiaryOptimizerAndPopulation) {
    using namespace invergent;

    // MLSL-LDS is deterministic and requires an explicitly selected local optimizer.
    auto options = nlopt_test_options(nlopt::GN_MLSL_LDS);
    options.nlopt->local_algorithm = nlopt::LN_BOBYQA;
    options.nlopt->population = 3;
    options.nlopt->max_evaluations = 60;
    options.nlopt->stop_value = 1e-12;

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 },
        { .initial = { 0.0 }, .lower = { -5.0 }, .upper = { 5.0 } },
        options
    );

    // Compare the public integration against the same native configuration.
    nlopt::opt native(nlopt::GN_MLSL_LDS, 1);
    native.set_lower_bounds(std::vector<double>{ -5.0 });
    native.set_upper_bounds(std::vector<double>{ 5.0 });
    native.set_population(3);
    native.set_maxeval(60);
    native.set_xtol_rel(1e-9);
    native.set_stopval(1e-12);

    nlopt::opt local(nlopt::LN_BOBYQA, 1);
    local.set_maxeval(60);
    local.set_xtol_rel(1e-9);
    local.set_stopval(1e-12);
    native.set_local_optimizer(local);

    native.set_min_objective(
        [](unsigned, const double* x, double*, void*) {
            const double residual = x[0] - 3.0;
            return 0.5 * residual * residual;
        },
        nullptr
    );

    std::vector<double> x{ 0.0 };
    double objective = 0.0;
    const auto status = native.optimize(x, objective);

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.nlopt_result_code);
    ASSERT_TRUE(result.num_objective_evaluations);
    ASSERT_TRUE(result.final_cost);
    EXPECT_EQ(*result.nlopt_result_code, static_cast<int>(status));
    EXPECT_EQ(*result.num_objective_evaluations, native.get_numevals());
    EXPECT_NEAR(result.parameters[0], x[0], 1e-8);
    EXPECT_NEAR(result.parameters[0], 3.0, 1e-5);
    EXPECT_NEAR(*result.final_cost, objective, 1e-12);
}

TEST(Inversion, NloptAbsoluteAndObjectiveStopping) {
    using namespace invergent;

    const auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
    };

    for (const auto stop : { nlopt::FTOL_REACHED, nlopt::XTOL_REACHED, nlopt::STOPVAL_REACHED }) {
        SCOPED_TRACE(static_cast<int>(stop));
        SolverOptions options;
        options.nlopt.emplace(nlopt::LN_NELDERMEAD);
        options.nlopt->max_evaluations = 500;

        if (stop == nlopt::FTOL_REACHED) {
            options.nlopt->ftol_abs = 1e-12;
        }
        else if (stop == nlopt::XTOL_REACHED) {
            options.nlopt->xtol_abs = 1e-9;
        }
        else {
            options.nlopt->stop_value = 1e-12;
        }

        const auto result = solve(
            model, { 3.0 },
            { .initial = { 0.0 }, .lower = { -5.0 }, .upper = { 5.0 } },
            options
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.nlopt_result_code);
        EXPECT_EQ(*result.nlopt_result_code, static_cast<int>(stop));
        EXPECT_EQ(result.converged, stop != nlopt::STOPVAL_REACHED);
        EXPECT_NEAR(result.parameters[0], 3.0, 1e-5);
    }
}

TEST(Inversion, NloptTimeLimit) {
    using namespace invergent;

    SolverOptions options;
    options.nlopt.emplace(nlopt::LN_NELDERMEAD);
    options.nlopt->max_time = 0.001;
    options.nlopt->max_evaluations = 100;

    const auto result = solve(
        [](auto p, auto y) {
            // Ensure one evaluation alone exceeds the configured time limit.
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            y[0] = p[0];
            return true;
        },
        { 3.0 }, { .initial = { 0.0 }, .lower = { -5.0 }, .upper = { 5.0 } },
        options
    );

    ASSERT_TRUE(result.nlopt_result_code);
    EXPECT_EQ(*result.nlopt_result_code, static_cast<int>(nlopt::MAXTIME_REACHED));
    EXPECT_FALSE(result.converged);
}

TEST(Inversion, NloptInfeasibleFreeCoordinates) {
    using namespace invergent;

    Problem problem;
    const auto id = problem.add_parameters({
        .initial = { 0.5 }, .lower = { 0.0 }, .upper = { 1.0 }
    });

    problem.add_model({ id }, { 0.5 }, [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
    });

    problem.add_inequality_constraint({ id }, { 1e-8, 1e-8 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] - 0.25;
            y[1] = 0.75 - p[0][0];
            return true;
        });

    const auto result = solve(problem, nlopt_test_options(nlopt::LN_COBYLA));
    ASSERT_TRUE(result.nlopt_result_code);
    EXPECT_FALSE(result.solution_usable);
    EXPECT_FALSE(result.predicted);
    EXPECT_FALSE(result.residuals);

    if (*result.nlopt_result_code > 0 ||
        *result.nlopt_result_code == static_cast<int>(nlopt::ROUNDOFF_LIMITED)) {
        ASSERT_TRUE(result.constraints_met);
        EXPECT_FALSE(*result.constraints_met);
        ASSERT_TRUE(result.constraint_values);
        ASSERT_EQ(result.constraint_values->size(), 2u);
        EXPECT_GT(std::max((*result.constraint_values)[0],
            (*result.constraint_values)[1]), 1e-8);
    }
}
