#include <gtest/gtest.h>
#include <invergent/invergent.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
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

    EXPECT_NEAR(uncertainty.variances[0], 2.5, 1e-10);

    EXPECT_NEAR(
        uncertainty.standard_errors[0],
        std::sqrt(2.5),
        1e-10
    );

    ASSERT_TRUE(uncertainty.correlation);

    EXPECT_NEAR(
        (*uncertainty.correlation)[1],
        -2.0 / std::sqrt(5.0),
        1e-10
    );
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

    EXPECT_EQ(analysis.raw_jacobian.rows, 3u);
    EXPECT_EQ(analysis.weighted_jacobian.rows, 3u);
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

    EXPECT_THROW(
        (void)solve<Diff::Analytical>(
            model,
            { 3.0 },
            {
                .initial = { 1.0 },
                .lower = { 0.0 },
                .upper = { 5.0 }
            },
            options
        ),
        std::logic_error
    );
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