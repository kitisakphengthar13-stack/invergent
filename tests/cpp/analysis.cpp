#include <gtest/gtest.h>
#include <invergent/invergent.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <span>
#include <vector>

namespace {

    using namespace invergent;

    double jacobian_at(
        const SparseJacobian& jacobian,
        std::size_t row,
        std::size_t column
    ) {
        for (int k = jacobian.row_offsets.at(row);
            k < jacobian.row_offsets.at(row + 1); ++k) {

            if (jacobian.column_indices[k] ==
                static_cast<int>(column)) {
                return jacobian.values[k];
            }
        }

        return 0.0;
    }

    void expect_jacobian(
        const SparseJacobian& jacobian,
        std::size_t rows,
        std::size_t columns,
        const std::vector<double>& expected,
        double tolerance = 1e-12
    ) {
        ASSERT_EQ(jacobian.rows, rows);
        ASSERT_EQ(jacobian.columns, columns);
        ASSERT_EQ(expected.size(), rows * columns);
        ASSERT_EQ(jacobian.row_offsets.size(), rows + 1);
        ASSERT_EQ(jacobian.column_indices.size(), jacobian.values.size());
        ASSERT_EQ(jacobian.row_offsets.front(), 0);
        ASSERT_GE(jacobian.row_offsets.back(), 0);
        ASSERT_EQ(static_cast<std::size_t>(jacobian.row_offsets.back()),
            jacobian.values.size());

        for (std::size_t row = 0; row < rows; ++row) {
            SCOPED_TRACE(row);
            const int begin = jacobian.row_offsets[row];
            const int end = jacobian.row_offsets[row + 1];
            ASSERT_GE(begin, 0);
            ASSERT_GE(end, begin);
            ASSERT_LE(static_cast<std::size_t>(end), jacobian.values.size());
            std::vector<bool> seen(columns, false);

            for (int i = begin; i < end; ++i) {
                const int col = jacobian.column_indices[i];
                ASSERT_GE(col, 0);
                ASSERT_LT(static_cast<std::size_t>(col), columns);
                EXPECT_FALSE(seen[col]);
                seen[col] = true;
                EXPECT_NEAR(jacobian.values[i], expected[row * columns + col], tolerance);
            }

            for (std::size_t col = 0; col < columns; ++col) {
                if (!seen[col]) {
                    EXPECT_NEAR(expected[row * columns + col], 0.0, tolerance);
                }
            }
        }
    }

    Result weighted_problem(RankMethod method) {
        SolverOptions options;

        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty = UncertaintyOptions{
            .noise_variance = 2.0
        };

        return solve(
            [](auto p, auto y) {
                y[0] = p[0] + p[1];
                y[1] = p[1];
                y[2] = p[0];

                return true;
            },
            { 5.0, 3.0, 100.0 },
            { .initial = { 1.0, 1.0 } },
            options,
            { .weights = { 4.0, 1.0, 0.0 } }
        );
    }

    SolverOptions nlopt_analysis_options(
        nlopt::algorithm algorithm
    ) {
        SolverOptions options;

        options.nlopt.emplace(algorithm);
        options.nlopt->max_evaluations = 500;
        options.nlopt->xtol_rel = 1e-10;
        options.nlopt->ftol_rel = 1e-12;

        options.analysis.emplace();

        return options;
    }

} // namespace

TEST(Analysis, DisabledByDefault) {
    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 },
        { .initial = { 1.0 } }
    );

    ASSERT_TRUE(result.solution_usable);

    EXPECT_FALSE(result.analysis.has_value());
    EXPECT_TRUE(result.analysis_message.empty());
}

TEST(Analysis, WeightedSensitivityAndCovariance) {
    const auto result = weighted_problem(RankMethod::DenseSVD);

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.raw_jacobian.rows, 3u);
    EXPECT_EQ(analysis.raw_jacobian.columns, 2u);

    EXPECT_EQ(analysis.rank, 2u);
    EXPECT_EQ(analysis.nullity, 0u);

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 0, 0), 1.0
    );

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.weighted_jacobian, 0, 0), 2.0
    );

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 2, 0), 1.0
    );

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.weighted_jacobian, 2, 0), 0.0
    );

    ASSERT_EQ(analysis.raw_sensitivity.size(), 2u);
    ASSERT_EQ(analysis.weighted_sensitivity.size(), 2u);

    EXPECT_NEAR(
        analysis.raw_sensitivity[0],
        std::sqrt(2.0),
        1e-12
    );

    EXPECT_DOUBLE_EQ(
        analysis.weighted_sensitivity[0], 2.0
    );

    EXPECT_NEAR(
        analysis.weighted_sensitivity[1],
        std::sqrt(5.0),
        1e-12
    );

    ASSERT_TRUE(analysis.singular_values);
    ASSERT_EQ(analysis.singular_values->size(), 2u);
    ASSERT_TRUE(analysis.condition_number);

    expect_jacobian(analysis.raw_jacobian, 3, 2, { 1, 1, 0, 1, 1, 0 });
    expect_jacobian(analysis.weighted_jacobian, 3, 2, { 2, 2, 0, 1, 0, 0 });
    EXPECT_NEAR(analysis.raw_sensitivity[1], std::sqrt(2.0), 1e-12);
    EXPECT_EQ(analysis.free_parameter_indices, (std::vector<std::size_t>{ 0, 1 }));

    // Eigenvalues of J_w^T J_w = [[4,4],[4,5]].
    const double largest = std::sqrt((9.0 + std::sqrt(65.0)) / 2.0);
    const double smallest = std::sqrt((9.0 - std::sqrt(65.0)) / 2.0);
    EXPECT_NEAR((*analysis.singular_values)[0], largest, 1e-12);
    EXPECT_NEAR((*analysis.singular_values)[1], smallest, 1e-12);
    EXPECT_NEAR(*analysis.condition_number, largest / smallest, 1e-12);

    ASSERT_TRUE(analysis.uncertainty)
        << analysis.uncertainty_message;

    const auto& uncertainty = *analysis.uncertainty;

    EXPECT_DOUBLE_EQ(uncertainty.noise_variance, 2.0);
    EXPECT_EQ(uncertainty.degrees_of_freedom, 0u);

    ASSERT_EQ(uncertainty.covariance.size(), 4u);

    EXPECT_NEAR(uncertainty.covariance[0], 2.5, 1e-10);
    EXPECT_NEAR(uncertainty.covariance[1], -2.0, 1e-10);
    EXPECT_NEAR(uncertainty.covariance[2], -2.0, 1e-10);
    EXPECT_NEAR(uncertainty.covariance[3], 2.0, 1e-10);

    ASSERT_EQ(uncertainty.variances.size(), 2u);
    ASSERT_EQ(uncertainty.standard_errors.size(), 2u);
    EXPECT_NEAR(uncertainty.variances[0], 2.5, 1e-10);

    EXPECT_NEAR(
        uncertainty.standard_errors[0],
        std::sqrt(2.5),
        1e-10
    );

    EXPECT_NEAR(uncertainty.variances[1], 2.0, 1e-10);
    EXPECT_NEAR(uncertainty.standard_errors[1], std::sqrt(2.0), 1e-10);

    ASSERT_TRUE(uncertainty.correlation);
    ASSERT_EQ(uncertainty.correlation->size(), 4u);
    const double correlation = -2.0 / std::sqrt(5.0);
    EXPECT_NEAR((*uncertainty.correlation)[0], 1.0, 1e-10);
    EXPECT_NEAR((*uncertainty.correlation)[1], correlation, 1e-10);
    EXPECT_NEAR((*uncertainty.correlation)[2], correlation, 1e-10);
    EXPECT_NEAR((*uncertainty.correlation)[3], 1.0, 1e-10);
}

TEST(Analysis, SparseCovariance) {
    const auto result = weighted_problem(RankMethod::SparseQR);

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.rank, 2u);
    EXPECT_EQ(analysis.nullity, 0u);

    EXPECT_FALSE(analysis.singular_values.has_value());
    EXPECT_FALSE(analysis.condition_number.has_value());

    ASSERT_TRUE(analysis.uncertainty)
        << analysis.uncertainty_message;

    const auto& covariance = analysis.uncertainty->covariance;

    ASSERT_EQ(covariance.size(), 4u);

    EXPECT_NEAR(covariance[0], 2.5, 1e-10);
    EXPECT_NEAR(covariance[1], -2.0, 1e-10);
    EXPECT_NEAR(covariance[2], -2.0, 1e-10);
    EXPECT_NEAR(covariance[3], 2.0, 1e-10);

    expect_jacobian(analysis.raw_jacobian, 3, 2, { 1, 1, 0, 1, 1, 0 });
    expect_jacobian(analysis.weighted_jacobian, 3, 2, { 2, 2, 0, 1, 0, 0 });
}

TEST(Analysis, RankDeficiencyAndNullSpace) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->compute_null_space = true;
    options.analysis->uncertainty = UncertaintyOptions{
        .noise_variance = 1.0
    };

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            y[1] = 2.0 * (p[0] + p[1]);

            return true;
        },
        { 3.0, 6.0 },
        { .initial = { 1.0, 2.0 } },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.rank, 1u);
    EXPECT_EQ(analysis.nullity, 1u);

    ASSERT_TRUE(analysis.condition_number);
    EXPECT_TRUE(std::isinf(*analysis.condition_number));

    ASSERT_TRUE(analysis.null_space);
    ASSERT_EQ(analysis.null_space->size(), 2u);

    const auto& direction = *analysis.null_space;

    EXPECT_NEAR(direction[0] + direction[1], 0.0, 1e-12);

    EXPECT_NEAR(
        std::hypot(direction[0], direction[1]),
        1.0,
        1e-12
    );

    EXPECT_FALSE(analysis.uncertainty.has_value());
    EXPECT_FALSE(analysis.uncertainty_message.empty());
}

TEST(Analysis, SparseAllZeroWeights) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->rank_method = RankMethod::SparseQR;

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 },
        { .initial = { 1.0 } },
        options,
        { .weights = { 0.0 } }
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.rank, 0u);
    EXPECT_EQ(analysis.nullity, 1u);

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 0, 0), 1.0
    );

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.weighted_jacobian, 0, 0), 0.0
    );
}

TEST(Analysis, FixedAndReorderedCoordinates) {
    Problem problem;

    const double infinity =
        std::numeric_limits<double>::infinity();

    const auto a = problem.add_parameters({
        .initial = { 2.0, 4.0 },
        .fixed_indices = { 1 }
        });

    const auto b = problem.add_parameters({
        .initial = { 3.0, 5.0 },
        .lower = { -infinity, 5.0 },
        .upper = { infinity, 5.0 }
        });

    const auto c = problem.add_parameters({
        .initial = { 7.0 },
        .fixed_indices = { 0 }
        });

    problem.add_model(
        { b, a, c },
        { 15.0, 8.0 },
        [](auto const* const* p, auto y) {
            y[0] = 2.0 * p[0][0] + p[1][0] + p[2][0];
            y[1] = p[1][0] - p[0][0] + p[1][1] + p[0][1];

            return true;
        }
    );

    problem.add_model(
        { c },
        { 7.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0];
            return true;
        }
    );

    SolverOptions options;

    options.analysis.emplace();
    options.analysis->rank_method = RankMethod::SparseQR;

    const auto result = solve(problem, options);

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(
        analysis.free_parameter_indices,
        (std::vector<std::size_t>{ 0, 2 })
    );

    const auto& jacobian = analysis.raw_jacobian;

    ASSERT_EQ(jacobian.rows, 3u);
    ASSERT_EQ(jacobian.columns, 2u);

    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 0, 0), 1.0);
    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 0, 1), 2.0);

    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 1, 0), 1.0);
    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 1, 1), -1.0);

    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 2, 0), 0.0);
    EXPECT_DOUBLE_EQ(jacobian_at(jacobian, 2, 1), 0.0);

    EXPECT_EQ(analysis.rank, 2u);
}

TEST(Analysis, AllParametersFixed) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->compute_null_space = true;
    options.analysis->uncertainty.emplace();

    const auto result = solve<Diff::Analytical>(
        [](
            std::span<const double> p,
            std::span<double> y,
            std::span<double> jacobian
            ) {
                if (!jacobian.empty()) {
                    throw std::logic_error(
                        "Unexpected Jacobian request."
                    );
                }

                y[0] = p[0];

                return true;
        },
        { 3.0 },
        {
            .initial = { 2.0 },
            .fixed_indices = { 0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_TRUE(analysis.free_parameter_indices.empty());

    EXPECT_EQ(analysis.raw_jacobian.rows, 1u);
    EXPECT_EQ(analysis.raw_jacobian.columns, 0u);

    EXPECT_EQ(
        analysis.raw_jacobian.row_offsets,
        (std::vector<int>{ 0, 0 })
    );

    EXPECT_EQ(analysis.rank, 0u);
    EXPECT_EQ(analysis.nullity, 0u);

    ASSERT_TRUE(analysis.null_space);
    EXPECT_TRUE(analysis.null_space->empty());

    EXPECT_FALSE(analysis.uncertainty.has_value());
}

TEST(Analysis, EstimatedNoiseVariance) {
    SolverOptions options;
    options.function_tolerance = 1e-12;

    options.analysis.emplace();
    options.analysis->uncertainty.emplace();

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            y[1] = p[0];

            return true;
        },
        { 1.0, 3.0 },
        { .initial = { 0.0 } },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    ASSERT_TRUE(analysis.uncertainty)
        << analysis.uncertainty_message;

    const auto& uncertainty = *analysis.uncertainty;

    EXPECT_EQ(uncertainty.degrees_of_freedom, 1u);
    EXPECT_NEAR(uncertainty.noise_variance, 2.0, 1e-8);
    EXPECT_NEAR(uncertainty.covariance[0], 1.0, 1e-8);
    EXPECT_NEAR(uncertainty.standard_errors[0], 1.0, 1e-8);
}

TEST(Analysis, InsufficientDegreesOfFreedom) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->uncertainty.emplace();

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 },
        { .initial = { 3.0 } },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_EQ(result.analysis->rank, 1u);
    EXPECT_FALSE(result.analysis->uncertainty.has_value());
    EXPECT_FALSE(result.analysis->uncertainty_message.empty());
}

TEST(Analysis, ExcludesRegularizationFromIdentifiability) {
    Problem problem;

    const auto id = problem.add_parameters({
        .initial = { 1.0, 2.0 }
        });

    problem.add_model(
        { id },
        { 3.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][0] + p[0][1];
            return true;
        }
    );

    problem.add_regularization(
        { id },
        { 2.0 },
        [](auto const* const* p, auto y) {
            y[0] = p[0][1];
            return true;
        }
    );

    SolverOptions options;

    options.analysis.emplace();
    options.analysis->compute_null_space = true;

    options.analysis->uncertainty = UncertaintyOptions{
        .noise_variance = 1.0
    };

    const auto result = solve(problem, options);

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.raw_jacobian.rows, 1u);
    EXPECT_EQ(analysis.rank, 1u);
    EXPECT_EQ(analysis.nullity, 1u);

    ASSERT_TRUE(analysis.null_space);
    ASSERT_EQ(analysis.null_space->size(), 2u);

    EXPECT_FALSE(analysis.uncertainty.has_value());
    EXPECT_EQ(
        analysis.uncertainty_message,
        "Regularized covariance is not implemented."
    );
}

TEST(Analysis, RobustLossDoesNotChangeRawJacobian) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->uncertainty.emplace();

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 },
        { .initial = { 3.0 } },
        options,
        {
            .loss = RobustLoss{ Loss::Huber, 1.0 }
        }
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 0, 0), 1.0
    );

    EXPECT_EQ(analysis.rank, 1u);
    EXPECT_FALSE(analysis.uncertainty.has_value());

    EXPECT_EQ(
        analysis.uncertainty_message,
        "Robust-loss covariance is not implemented."
    );
}

TEST(Analysis, ActiveBoundUncertaintyUnavailable) {
    SolverOptions options;

    options.analysis.emplace();
    options.analysis->uncertainty = UncertaintyOptions{
        .noise_variance = 1.0
    };

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 2.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 },
            .upper = { 1.0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_DOUBLE_EQ(result.parameters[0], 1.0);
    EXPECT_EQ(result.analysis->rank, 1u);
    EXPECT_FALSE(result.analysis->uncertainty.has_value());
    EXPECT_EQ(
        result.analysis->uncertainty_message,
        "An estimated parameter is at an active bound."
    );
}

TEST(Analysis, NumericDifferentiation) {
    SolverOptions options;
    options.analysis.emplace();

    const auto result = solve<Diff::Numeric>(
        [](std::span<const double> p, std::span<double> y) {
            y[0] = p[0] * p[0];
            return true;
        },
        { 4.0 },
        { .initial = { 2.0 } },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_NEAR(
        jacobian_at(result.analysis->raw_jacobian, 0, 0),
        4.0,
        1e-6
    );
}

TEST(Analysis, AnalyticalDifferentiation) {
    SolverOptions options;
    options.analysis.emplace();

    const auto result = solve<Diff::Analytical>(
        [](
            std::span<const double> p,
            std::span<double> y,
            std::span<double> jacobian
            ) {
                y[0] = 3.0 * p[0];

                if (!jacobian.empty()) {
                    jacobian[0] = 3.0;
                }

                return true;
        },
        { 6.0 },
        { .initial = { 1.0 } },
        options
    );

    ASSERT_TRUE(result.solution_usable);
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_DOUBLE_EQ(
        jacobian_at(result.analysis->raw_jacobian, 0, 0),
        3.0
    );
}

TEST(Analysis, NloptDerivativeFree) {
    auto options = nlopt_analysis_options(nlopt::LN_BOBYQA);

    const auto result = solve<Diff::Analytical>(
        [](
            std::span<const double> p,
            std::span<double> y,
            std::span<double> jacobian
            ) {
                y[0] = p[0];

                if (!jacobian.empty()) {
                    jacobian[0] = 1.0;
                }

                return true;
        },
        { 3.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 },
            .upper = { 5.0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
    EXPECT_EQ(result.analysis->rank, 1u);

    EXPECT_DOUBLE_EQ(
        jacobian_at(result.analysis->raw_jacobian, 0, 0),
        1.0
    );
}

TEST(Analysis, PreservesAnalysisException) {
    auto options = nlopt_analysis_options(nlopt::LN_BOBYQA);

    auto model = [](
        std::span<const double> p,
        std::span<double> y,
        std::span<double> jacobian
        ) {
            if (!jacobian.empty()) {
                throw std::logic_error("Jacobian evaluation failed.");
            }

            y[0] = p[0];

            return true;
        };

    try {
        (void)solve<Diff::Analytical>(
            model,
            { 3.0 },
            {
                .initial = { 1.0 },
                .lower = { 0.0 },
                .upper = { 5.0 }
            },
            options
        );
        FAIL() << "Expected the original analysis callback exception.";
    }
    catch (const std::logic_error& error) {
        EXPECT_STREQ(error.what(), "Jacobian evaluation failed.");
    }
}

TEST(Analysis, ReportsJacobianEvaluationFailure) {
    auto options = nlopt_analysis_options(nlopt::LN_BOBYQA);

    const auto result = solve<Diff::Analytical>(
        [](
            std::span<const double> p,
            std::span<double> y,
            std::span<double> jacobian
            ) {
                if (!jacobian.empty()) {
                    return false;
                }

                y[0] = p[0];

                return true;
        },
        { 3.0 },
        {
            .initial = { 1.0 },
            .lower = { 0.0 },
            .upper = { 5.0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;

    EXPECT_FALSE(result.analysis.has_value());
    EXPECT_FALSE(result.analysis_message.empty());
    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
}

TEST(Analysis, InvalidOptions) {
    SolverOptions options;
    options.analysis.emplace();

    auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
        };

    options.analysis->relative_rank_threshold = -1.0;

    EXPECT_THROW(
        (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
        std::invalid_argument
    );

    options.analysis->relative_rank_threshold.reset();

    options.analysis->rank_method = RankMethod::SparseQR;
    options.analysis->compute_null_space = true;

    EXPECT_THROW(
        (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
        std::invalid_argument
    );

    options.analysis->compute_null_space = false;
    options.analysis->uncertainty = UncertaintyOptions{
        .noise_variance = -1.0
    };

    EXPECT_THROW(
        (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
        std::invalid_argument
    );
}

TEST(Analysis, ExcludesNonlinearConstraintsFromJacobian) {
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

    auto options = nlopt_analysis_options(nlopt::LD_SLSQP);

    options.analysis->uncertainty = UncertaintyOptions{
        .noise_variance = 1.0
    };

    const auto result = solve(problem, options);

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    const auto& analysis = *result.analysis;

    EXPECT_EQ(analysis.raw_jacobian.rows, 2u);
    EXPECT_EQ(analysis.raw_jacobian.columns, 2u);
    EXPECT_EQ(analysis.rank, 2u);

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 0, 0), 1.0
    );

    EXPECT_DOUBLE_EQ(
        jacobian_at(analysis.raw_jacobian, 1, 1), 1.0
    );

    EXPECT_FALSE(analysis.uncertainty.has_value());

    EXPECT_EQ(
        analysis.uncertainty_message,
        "Constrained covariance is not implemented."
    );
}

#ifdef INVERGENT_ENABLE_CUDA

TEST(Analysis, CudaBackend) {
    SolverOptions options;

    options.backend = Backend::CUDA;
    options.analysis.emplace();

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0] * p[0];
            return true;
        },
        { 9.0 },
        {
            .initial = { 2.0 },
            .lower = { 0.0 }
        },
        options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;

    EXPECT_NEAR(result.parameters[0], 3.0, 1e-6);
    EXPECT_EQ(result.analysis->rank, 1u);

    EXPECT_NEAR(
        jacobian_at(result.analysis->raw_jacobian, 0, 0),
        6.0,
        1e-6
    );
}

#endif

TEST(Analysis, RankThresholdsAndConditioning) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));

        for (const double threshold : { 1e-6, 1e-2 }) {
            SCOPED_TRACE(threshold);
            SolverOptions options;
            options.analysis.emplace();
            options.analysis->rank_method = method;
            if (method == RankMethod::DenseSVD) {
                options.analysis->relative_rank_threshold = threshold;
            }
            else {
                options.analysis->sparse_pivot_threshold = threshold;
            }

            const auto result = solve(
                [](auto p, auto y) {
                    y[0] = p[0];
                    y[1] = 1e-4 * p[1];
                    return true;
                },
                { 1.0, 1e-4 }, { .initial = { 1.0, 1.0 } }, options
            );

            ASSERT_TRUE(result.solution_usable) << result.message;
            ASSERT_TRUE(result.analysis) << result.analysis_message;
            const auto& analysis = *result.analysis;
            const std::size_t expected_rank = threshold < 1e-4 ? 2u : 1u;
            EXPECT_EQ(analysis.rank, expected_rank);
            EXPECT_EQ(analysis.nullity, 2u - expected_rank);

            if (method == RankMethod::DenseSVD) {
                ASSERT_TRUE(analysis.singular_values);
                ASSERT_EQ(analysis.singular_values->size(), 2u);
                EXPECT_NEAR((*analysis.singular_values)[0], 1.0, 1e-12);
                EXPECT_NEAR((*analysis.singular_values)[1], 1e-4, 1e-12);
                ASSERT_TRUE(analysis.condition_number);
                if (expected_rank == 2u) {
                    EXPECT_NEAR(*analysis.condition_number, 1e4, 1e-8);
                }
                else {
                    EXPECT_TRUE(std::isinf(*analysis.condition_number));
                }
            }
        }
    }
}

TEST(Analysis, SparseNonzeroRankDeficiency) {
    SolverOptions options;
    options.analysis.emplace();
    options.analysis->rank_method = RankMethod::SparseQR;
    options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0] + p[1];
            y[1] = 2.0 * (p[0] + p[1]);
            return true;
        },
        { 3.0, 6.0 }, { .initial = { 1.0, 2.0 } }, options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;
    const auto& analysis = *result.analysis;
    expect_jacobian(analysis.weighted_jacobian, 2, 2, { 1, 1, 2, 2 });
    EXPECT_EQ(analysis.rank, 1u);
    EXPECT_EQ(analysis.nullity, 1u);
    EXPECT_FALSE(analysis.uncertainty);
    EXPECT_FALSE(analysis.uncertainty_message.empty());
}

TEST(Analysis, MultidimensionalNullSpace) {
    SolverOptions options;
    options.analysis.emplace();
    options.analysis->compute_null_space = true;

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0] + 2.0 * p[1];
            y[1] = p[2] + p[3];
            return true;
        },
        { 3.0, 2.0 }, { .initial = { 1.0, 1.0, 1.0, 1.0 } }, options
    );

    ASSERT_TRUE(result.solution_usable) << result.message;
    ASSERT_TRUE(result.analysis) << result.analysis_message;
    const auto& analysis = *result.analysis;
    EXPECT_EQ(analysis.rank, 2u);
    EXPECT_EQ(analysis.nullity, 2u);
    ASSERT_TRUE(analysis.null_space);
    const auto& basis = *analysis.null_space;
    ASSERT_EQ(basis.size(), 8u);

    // Each direction must satisfy Jv = 0 and the basis must satisfy V^T V = I.
    for (std::size_t col = 0; col < 2; ++col) {
        EXPECT_NEAR(basis[col] + 2.0 * basis[2 + col], 0.0, 1e-12);
        EXPECT_NEAR(basis[4 + col] + basis[6 + col], 0.0, 1e-12);
        for (std::size_t other = 0; other < 2; ++other) {
            double dot = 0.0;
            for (std::size_t row = 0; row < 4; ++row) {
                dot += basis[2 * row + col] * basis[2 * row + other];
            }
            EXPECT_NEAR(dot, col == other ? 1.0 : 0.0, 1e-12);
        }
    }
}

TEST(Analysis, DenseZeroWeightsAndSparseFixedParameters) {
    SolverOptions options;
    options.analysis.emplace();
    options.analysis->compute_null_space = true;
    options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

    const auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
    };
    const auto zero = solve(model, { 3.0 }, { .initial = { 1.0 } },
        options, { .weights = { 0.0 } });

    ASSERT_TRUE(zero.solution_usable);
    ASSERT_TRUE(zero.analysis) << zero.analysis_message;
    EXPECT_EQ(zero.analysis->rank, 0u);
    EXPECT_EQ(zero.analysis->nullity, 1u);
    expect_jacobian(zero.analysis->raw_jacobian, 1, 1, { 1.0 });
    expect_jacobian(zero.analysis->weighted_jacobian, 1, 1, { 0.0 });
    ASSERT_TRUE(zero.analysis->null_space);
    ASSERT_EQ(zero.analysis->null_space->size(), 1u);
    EXPECT_NEAR(std::abs((*zero.analysis->null_space)[0]), 1.0, 1e-12);
    EXPECT_FALSE(zero.analysis->uncertainty);

    options.analysis->rank_method = RankMethod::SparseQR;
    options.analysis->compute_null_space = false;

    const auto fixed = solve(model, { 3.0 },
        { .initial = { 1.0 }, .fixed_indices = { 0 } }, options);
    ASSERT_TRUE(fixed.solution_usable);
    ASSERT_TRUE(fixed.analysis) << fixed.analysis_message;
    EXPECT_TRUE(fixed.analysis->free_parameter_indices.empty());
    expect_jacobian(fixed.analysis->raw_jacobian, 1, 0, {});
    expect_jacobian(fixed.analysis->weighted_jacobian, 1, 0, {});
    EXPECT_EQ(fixed.analysis->rank, 0u);
    EXPECT_EQ(fixed.analysis->nullity, 0u);
    EXPECT_FALSE(fixed.analysis->singular_values);
    EXPECT_FALSE(fixed.analysis->condition_number);
    EXPECT_FALSE(fixed.analysis->null_space);
    EXPECT_FALSE(fixed.analysis->uncertainty);
}

TEST(Analysis, CovarianceCoordinateOrdering) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

        const auto result = solve(
            [](auto p, auto y) {
                y[0] = p[0] + 2.0 * p[1];
                y[1] = p[0] + 3.0 * p[2];
                y[2] = p[0];
                return true;
            },
            { 3.0, 4.0, 1.0 }, { .initial = { 1.0, 1.0, 1.0 } }, options
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.analysis) << result.analysis_message;
        const auto& analysis = *result.analysis;
        ASSERT_TRUE(analysis.uncertainty) << analysis.uncertainty_message;
        EXPECT_EQ(analysis.free_parameter_indices, (std::vector<std::size_t>{ 0, 1, 2 }));
        EXPECT_EQ(analysis.rank, 3u);

        // x0 = y2, x1 = (y0-y2)/2, x2 = (y1-y2)/3.
        const std::vector<double> expected{
            1.0, -0.5, -1.0 / 3.0,
            -0.5, 0.5, 1.0 / 6.0,
            -1.0 / 3.0, 1.0 / 6.0, 2.0 / 9.0
        };
        const auto& covariance = analysis.uncertainty->covariance;
        ASSERT_EQ(covariance.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(covariance[i], expected[i], 1e-10);
        }
    }
}

TEST(Analysis, NonlinearCovariance) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.function_tolerance = 1e-12;
        options.parameter_tolerance = 1e-12;
        options.gradient_tolerance = 1e-12;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 2.0 };

        const auto result = solve(
            [](auto p, auto y) {
                y[0] = p[0] * p[0] + p[1];
                y[1] = p[1];
                y[2] = p[0] * p[0] - p[1];
                return true;
            },
            { 7.0, 3.0, 1.0 }, { .initial = { 1.0, 1.0 } },
            options, { .weights = { 1.0, 2.0, 3.0 } }
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.converged) << result.message;
        ASSERT_EQ(result.parameters.size(), 2u);
        EXPECT_NEAR(result.parameters[0], 2.0, 1e-9);
        EXPECT_NEAR(result.parameters[1], 3.0, 1e-9);
        ASSERT_TRUE(result.analysis) << result.analysis_message;
        const auto& analysis = *result.analysis;
        EXPECT_EQ(analysis.rank, 2u);
        expect_jacobian(analysis.raw_jacobian, 3, 2, { 4, 1, 0, 1, 4, -1 }, 1e-8);
        ASSERT_TRUE(analysis.uncertainty) << analysis.uncertainty_message;

        // At the solution, J^T W J = [64, -8; -8, 6].
        const std::vector<double> expected{ 0.0375, 0.05, 0.05, 0.4 };
        const auto& covariance = analysis.uncertainty->covariance;
        ASSERT_EQ(covariance.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(covariance[i], expected[i], 1e-9);
        }
    }
}

TEST(Analysis, WeightedEstimatedVarianceAndInactiveBounds) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty.emplace();

        const auto result = solve(
            [](auto p, auto y) {
                y[0] = p[0];
                y[1] = p[0];
                y[2] = p[0];
                return true;
            },
            { 1.0, 3.0, 100.0 },
            { .initial = { 2.5 }, .lower = { 0.0 }, .upper = { 5.0 } },
            options, { .weights = { 1.0, 3.0, 0.0 } }
        );

        ASSERT_TRUE(result.solution_usable) << result.message;
        ASSERT_TRUE(result.analysis) << result.analysis_message;
        ASSERT_TRUE(result.analysis->uncertainty) << result.analysis->uncertainty_message;
        const auto& uncertainty = *result.analysis->uncertainty;
        EXPECT_NEAR(result.parameters[0], 2.5, 1e-10);
        EXPECT_EQ(uncertainty.degrees_of_freedom, 1u);
        EXPECT_NEAR(uncertainty.noise_variance, 3.0, 1e-10);
        ASSERT_EQ(uncertainty.covariance.size(), 1u);
        EXPECT_NEAR(uncertainty.covariance[0], 0.75, 1e-10);
        ASSERT_EQ(uncertainty.standard_errors.size(), 1u);
        EXPECT_NEAR(uncertainty.standard_errors[0], std::sqrt(0.75), 1e-10);
    }
}

TEST(Analysis, NearBoundUncertaintyAvailable) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.function_tolerance = 1e-12;
        options.parameter_tolerance = 1e-12;
        options.gradient_tolerance = 1e-12;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

        for (const double target : { 1e-8, 1.0 - 1e-8 }) {
            SCOPED_TRACE(target);
            const auto result = solve(
                [](auto p, auto y) {
                    y[0] = p[0];
                    return true;
                },
                { target },
                { .initial = { 0.5 }, .lower = { 0.0 }, .upper = { 1.0 } },
                options
            );

            ASSERT_TRUE(result.solution_usable) << result.message;
            ASSERT_TRUE(result.converged) << result.message;
            ASSERT_EQ(result.parameters.size(), 1u);
            EXPECT_NEAR(result.parameters[0], target, 1e-10);
            EXPECT_GT(result.parameters[0], 0.0);
            EXPECT_LT(result.parameters[0], 1.0);
            ASSERT_TRUE(result.analysis) << result.analysis_message;
            const auto& analysis = *result.analysis;
            EXPECT_EQ(analysis.rank, 1u);
            ASSERT_TRUE(analysis.uncertainty) << analysis.uncertainty_message;
            ASSERT_EQ(analysis.uncertainty->covariance.size(), 1u);
            EXPECT_NEAR(analysis.uncertainty->covariance[0], 1.0, 1e-10);
        }
    }
}

TEST(Analysis, ZeroEstimatedVariance) {
    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty.emplace();

        const auto result = solve(
            [](auto p, auto y) {
                y[0] = p[0];
                y[1] = p[0];
                return true;
            },
            { 3.0, 3.0 }, { .initial = { 3.0 } }, options
        );

        ASSERT_TRUE(result.solution_usable);
        ASSERT_TRUE(result.analysis) << result.analysis_message;
        ASSERT_TRUE(result.analysis->uncertainty) << result.analysis->uncertainty_message;
        const auto& uncertainty = *result.analysis->uncertainty;
        EXPECT_EQ(uncertainty.degrees_of_freedom, 1u);
        EXPECT_DOUBLE_EQ(uncertainty.noise_variance, 0.0);
        EXPECT_EQ(uncertainty.covariance, (std::vector<double>{ 0.0 }));
        EXPECT_EQ(uncertainty.variances, (std::vector<double>{ 0.0 }));
        EXPECT_EQ(uncertainty.standard_errors, (std::vector<double>{ 0.0 }));
        EXPECT_FALSE(uncertainty.correlation);
    }
}

TEST(Analysis, NonconvergedEstimateUncertaintyUnavailable) {
    SolverOptions options;
    options.max_iterations = 0;
    options.analysis.emplace();
    options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

    const auto result = solve(
        [](auto p, auto y) {
            y[0] = p[0];
            return true;
        },
        { 3.0 }, { .initial = { 1.0 } }, options
    );

    ASSERT_TRUE(result.solution_usable);
    EXPECT_FALSE(result.converged);
    ASSERT_TRUE(result.analysis) << result.analysis_message;
    EXPECT_EQ(result.analysis->rank, 1u);
    EXPECT_FALSE(result.analysis->uncertainty);
    EXPECT_EQ(result.analysis->uncertainty_message,
        "The optimizer did not report convergence.");
}

TEST(Analysis, MixedDifferentiationAndOptimizationIsolation) {
    Problem problem;
    const auto a = problem.add_parameters({ .initial = { 0.0 } });
    const auto b = problem.add_parameters({ .initial = { 0.0 } });
    const auto c = problem.add_parameters({ .initial = { 0.0 } });

    problem.add_model({ b, a }, { 5.0 }, [](auto const* const* p, auto y) {
        y[0] = p[0][0] + p[1][0];
        return true;
    });

    problem.add_model<Diff::Numeric>({ a, b }, { -1.0 },
        [](double const* const* p, std::span<double> y) {
            y[0] = p[0][0] - p[1][0];
            return true;
        });

    problem.add_model<Diff::Analytical>({ a }, { 2.0 },
        [](double const* const* p, std::span<double> y,
           std::span<const std::span<double>> jacobians) {
            y[0] = p[0][0];
            if (!jacobians.empty() && !jacobians[0].empty()) {
                jacobians[0][0] = 1.0;
            }
            return true;
        });

    problem.add_regularization({ c }, { 4.0 }, [](auto const* const* p, auto y) {
        y[0] = p[0][0];
        return true;
    });

    const auto without = solve(problem);
    ASSERT_TRUE(without.solution_usable) << without.message;
    ASSERT_TRUE(without.final_cost);
    ASSERT_TRUE(without.predicted);
    ASSERT_TRUE(without.residuals);
    ASSERT_EQ(without.parameters.size(), 3u);
    EXPECT_NEAR(without.parameters[0], 2.0, 1e-6);
    EXPECT_NEAR(without.parameters[1], 3.0, 1e-6);
    EXPECT_NEAR(without.parameters[2], 4.0, 1e-6);

    for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
        SCOPED_TRACE(static_cast<int>(method));
        SolverOptions options;
        options.analysis.emplace();
        options.analysis->rank_method = method;
        options.analysis->uncertainty.emplace();

        const auto with = solve(problem, options);
        ASSERT_TRUE(with.solution_usable) << with.message;
        ASSERT_TRUE(with.analysis) << with.analysis_message;
        ASSERT_EQ(with.parameters.size(), without.parameters.size());
        for (std::size_t i = 0; i < with.parameters.size(); ++i) {
            EXPECT_NEAR(with.parameters[i], without.parameters[i], 1e-10);
        }
        ASSERT_TRUE(with.final_cost);
        EXPECT_NEAR(*with.final_cost, *without.final_cost, 1e-12);
        ASSERT_TRUE(with.predicted);
        ASSERT_TRUE(with.residuals);
        ASSERT_EQ(with.predicted->size(), without.predicted->size());
        ASSERT_EQ(with.residuals->size(), without.residuals->size());
        for (std::size_t i = 0; i < with.predicted->size(); ++i) {
            EXPECT_NEAR((*with.predicted)[i], (*without.predicted)[i], 1e-10);
            EXPECT_NEAR((*with.residuals)[i], (*without.residuals)[i], 1e-10);
        }

        const auto& analysis = *with.analysis;
        EXPECT_EQ(analysis.free_parameter_indices, (std::vector<std::size_t>{ 0, 1, 2 }));
        EXPECT_EQ(analysis.rank, 2u);
        EXPECT_EQ(analysis.nullity, 1u);
        ASSERT_EQ(analysis.raw_sensitivity.size(), 3u);
        EXPECT_NEAR(analysis.raw_sensitivity[0], std::sqrt(3.0), 1e-6);
        EXPECT_NEAR(analysis.raw_sensitivity[1], std::sqrt(2.0), 1e-6);
        EXPECT_DOUBLE_EQ(analysis.raw_sensitivity[2], 0.0);
        expect_jacobian(analysis.raw_jacobian, 3, 3,
            { 1, 1, 0, 1, -1, 0, 1, 0, 0 }, 1e-6);
        expect_jacobian(analysis.weighted_jacobian, 3, 3,
            { 1, 1, 0, 1, -1, 0, 1, 0, 0 }, 1e-6);
        EXPECT_FALSE(analysis.uncertainty);
        EXPECT_EQ(analysis.uncertainty_message, "Regularized covariance is not implemented.");
    }
}

TEST(Analysis, SkippedOnUnusableOrUnevaluatedSolution) {
    SolverOptions options;
    options.analysis.emplace();

    const auto unusable = solve<Diff::Numeric>(
        [](std::span<const double>, std::span<double>) { return false; },
        { 3.0 }, { .initial = { 1.0 } }, options
    );
    EXPECT_FALSE(unusable.solution_usable);
    EXPECT_FALSE(unusable.analysis);
    EXPECT_TRUE(unusable.analysis_message.empty());

    int calls = 0;
    const auto unevaluated = solve<Diff::Numeric>(
        [&calls](std::span<const double> p, std::span<double> y) {
            if (++calls != 1) {
                return false;
            }
            y[0] = p[0];
            return true;
        },
        { 3.0 }, { .initial = { 3.0 }, .fixed_indices = { 0 } }, options
    );

    ASSERT_TRUE(unevaluated.solution_usable) << unevaluated.message;
    EXPECT_FALSE(unevaluated.predicted);
    EXPECT_FALSE(unevaluated.residuals);
    EXPECT_FALSE(unevaluated.evaluation_message.empty());
    EXPECT_FALSE(unevaluated.analysis);
    EXPECT_TRUE(unevaluated.analysis_message.empty());
}

TEST(Analysis, InvalidThresholdAndVarianceValues) {
    const auto model = [](auto p, auto y) {
        y[0] = p[0];
        return true;
    };

    for (const double invalid : {
        0.0, -1.0, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()
    }) {
        for (const auto method : { RankMethod::DenseSVD, RankMethod::SparseQR }) {
            SolverOptions options;
            options.analysis.emplace();
            options.analysis->rank_method = method;

            if (method == RankMethod::DenseSVD) {
                options.analysis->relative_rank_threshold = invalid;
            }
            else {
                options.analysis->sparse_pivot_threshold = invalid;
            }
            EXPECT_THROW(
                (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
                std::invalid_argument
            );

            options.analysis->relative_rank_threshold.reset();
            options.analysis->sparse_pivot_threshold.reset();
            options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = invalid };
            EXPECT_THROW(
                (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
                std::invalid_argument
            );
        }
    }

    const AnalysisOptions invalid[] = {
        { .rank_method = static_cast<RankMethod>(-1) },
        { .sparse_pivot_threshold = 1e-8 },
        { .rank_method = RankMethod::SparseQR, .relative_rank_threshold = 1e-8 }
    };
    for (const auto& analysis : invalid) {
        SolverOptions options;
        options.analysis = analysis;
        EXPECT_THROW(
            (void)solve(model, { 3.0 }, { .initial = { 1.0 } }, options),
            std::invalid_argument
        );
    }
}

#ifdef INVERGENT_ENABLE_CUDA
TEST(Analysis, CudaSparseAndCpuConsistency) {
    const auto model = [](auto p, auto y) {
        y[0] = p[0] + p[1];
        y[1] = p[1];
        return true;
    };

    SolverOptions options;
    options.linear_solver = LinearSolver::SparseNormalCholesky;
    options.function_tolerance = 1e-12;
    options.analysis.emplace();
    options.analysis->rank_method = RankMethod::SparseQR;
    options.analysis->uncertainty = UncertaintyOptions{ .noise_variance = 1.0 };

    const auto cpu = solve(model, { 5.0, 3.0 }, { .initial = { 1.0, 1.0 } }, options);
    options.backend = Backend::CUDA;
    const auto gpu = solve(model, { 5.0, 3.0 }, { .initial = { 1.0, 1.0 } }, options);

    ASSERT_TRUE(cpu.solution_usable) << cpu.message;
    ASSERT_TRUE(gpu.solution_usable) << gpu.message;
    ASSERT_TRUE(cpu.analysis) << cpu.analysis_message;
    ASSERT_TRUE(gpu.analysis) << gpu.analysis_message;
    ASSERT_TRUE(cpu.analysis->uncertainty) << cpu.analysis->uncertainty_message;
    ASSERT_TRUE(gpu.analysis->uncertainty) << gpu.analysis->uncertainty_message;
    ASSERT_TRUE(gpu.linear_algebra_library);
    EXPECT_EQ(*gpu.linear_algebra_library, "CUDA_SPARSE");
    EXPECT_EQ(cpu.analysis->rank, 2u);
    EXPECT_EQ(gpu.analysis->rank, 2u);
    expect_jacobian(cpu.analysis->raw_jacobian, 2, 2, { 1, 1, 0, 1 });
    expect_jacobian(gpu.analysis->raw_jacobian, 2, 2, { 1, 1, 0, 1 });

    const std::vector<double> expected{ 2.0, -1.0, -1.0, 1.0 };
    const auto& a = cpu.analysis->uncertainty->covariance;
    const auto& b = gpu.analysis->uncertainty->covariance;
    ASSERT_EQ(a.size(), expected.size());
    ASSERT_EQ(b.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(a[i], expected[i], 1e-10);
        EXPECT_NEAR(b[i], expected[i], 1e-10);
    }
}
#endif
