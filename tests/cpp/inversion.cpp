#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include <invergent/invergent.hpp>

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
        invergent::solve(model, { 3.0 }, { .initial = { 1.0 } }),
        std::logic_error
    );
}