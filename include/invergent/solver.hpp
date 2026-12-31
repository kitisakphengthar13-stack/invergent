#pragma once

#include <invergent/problem.hpp>
#include <invergent/result.hpp>
#include <invergent/backend.hpp>
#include <nlopt.hpp>

namespace invergent {

    /**
     * @brief Native NLopt optimization configuration.
     *
     * The algorithm must be explicitly selected.
     * Unspecified stopping criteria retain their native defaults.
     */
    struct NloptOptions {
        explicit NloptOptions(nlopt::algorithm method)
            : algorithm(method) {
        }

        nlopt::algorithm algorithm;

        std::optional<int> max_evaluations;
        std::optional<double> max_time;

        std::optional<double> stop_value;

        std::optional<double> ftol_rel;
        std::optional<double> ftol_abs;

        std::optional<double> xtol_rel;
        std::optional<double> xtol_abs;

        std::optional<unsigned> population;

        std::optional<nlopt::algorithm> local_algorithm;
    };

    /**
     * @brief Configuration of the numerical estimation process.
     *
     * Ceres remains the default optimizer when nlopt is unset.
     */
    struct SolverOptions {
        LinearSolver linear_solver = LinearSolver::DenseQR;

        std::optional<int> max_iterations;
        std::optional<int> num_threads;

        std::optional<double> function_tolerance;
        std::optional<double> parameter_tolerance;
        std::optional<double> gradient_tolerance;

        std::vector<double> target_tolerances;

        Backend backend = Backend::CPU;

        // Selects complementary NLopt optimization when specified.
        std::optional<NloptOptions> nlopt;

        // Enables post-solve observation analysis.
        std::optional<AnalysisOptions> analysis;
    };

    /**
     * @brief Solves a structured inverse problem.
     *
     * Initial parameters remain unchanged. Estimated values are
     * returned in the Result object.
     */
    [[nodiscard]] Result solve(
        const Problem& problem,
        const SolverOptions& options = {}
    );

    /**
     * @brief Convenience interface for a single forward model.
     *
     * Constructs a Problem and delegates to the structured solver.
     * Analytical models receive an additional row-major Jacobian span.
     */
    template<Diff Method = Diff::Automatic, typename Model>
    [[nodiscard]] Result solve(
        Model&& model,
        std::vector<double> target,
        Parameters parameters,
        const SolverOptions& options = {},
        ModelOptions model_options = {}
    ) {
        Problem problem;

        const auto size = parameters.initial.size();

        const auto id = problem.add_parameters(
            std::move(parameters)
        );

        if constexpr (Method == Diff::Analytical) {
            auto adapted_model =
                [model = std::forward<Model>(model), size](
                    const double* const* blocks,
                    std::span<double> output,
                    std::span<const std::span<double>> jacobians
                    ) {
                        const auto jacobian = jacobians.empty()
                            ? std::span<double>{}
                        : jacobians.front();

                        return model(
                            std::span<const double>(blocks[0], size),
                            output,
                            jacobian
                        );
                };

            problem.add_model<Method>(
                { id },
                std::move(target),
                std::move(adapted_model),
                std::move(model_options)
            );
        }
        else {
            auto adapted_model =
                [model = std::forward<Model>(model), size](
                    auto const* const* blocks,
                    auto output
                    ) {
                        using Scalar =
                            typename decltype(output)::element_type;

                        return model(
                            std::span<const Scalar>(blocks[0], size),
                            output
                        );
                };

            problem.add_model<Method>(
                { id },
                std::move(target),
                std::move(adapted_model),
                std::move(model_options)
            );
        }

        return solve(problem, options);
    }

} // namespace invergent