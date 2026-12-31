#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <invergent/backend.hpp>
#include <invergent/analysis.hpp>

namespace invergent {

    /**
     * @brief Result of a numerical parameter estimation problem.
     *
     * Parameters and model outputs are stored in registration order.
     */
    struct Result {
        std::vector<double> parameters;
        std::vector<std::size_t> parameter_offsets;

        std::optional<std::vector<double>> predicted;
        std::optional<std::vector<double>> residuals;
        std::optional<double> final_cost;
        std::optional<bool> target_met;

        bool converged = false;
        bool solution_usable = false;

        std::string termination;
        std::string message;
        std::string evaluation_message;

        // Requested NLopt algorithm.
        std::optional<std::string> requested_nlopt_algorithm;

        // Native termination code, when NLopt is invoked.
        std::optional<int> nlopt_result_code;

        // Native objective evaluation count.
        std::optional<int> num_objective_evaluations;

        // Nonlinear constraint outputs in registration order.
        std::optional<std::vector<double>> constraint_values;
        std::optional<bool> constraints_met;

        // Requested execution configuration.
        std::optional<Backend> requested_backend;
        std::optional<LinearSolver> requested_linear_solver;

        // Native linear solver diagnostics.
        // Unset when no linear solver invocation was recorded.
        std::optional<std::string> linear_solver_used;
        std::optional<std::string> linear_algebra_library;

        // Number of native linear solver calls, when reported.
        std::optional<int> num_linear_solves;

        // Native solver timing statistics in seconds.
        std::optional<double> total_solver_time;
        std::optional<double> linear_solver_time;
        std::optional<double> residual_evaluation_time;
        std::optional<double> jacobian_evaluation_time;

        // Last recorded minimizer iteration, excluding the initial state.
        std::optional<int> num_iterations;

        // Optional post-solve observation analysis.
        std::optional<AnalysisResult> analysis;
        std::string analysis_message;

        /**
         * @brief Returns a read-only view of a parameter block.
         *
         * The view requires an lvalue Result and remains valid only while
         * the underlying parameter storage remains valid.
         */
        [[nodiscard]] std::span<const double>
            parameter_block(std::size_t id) const & {
            if (parameter_offsets.empty() ||
                id >= parameter_offsets.size() - 1) {
                throw std::out_of_range("Invalid parameter block ID.");
            }

            return std::span<const double>(parameters).subspan(
                parameter_offsets[id],
                parameter_offsets[id + 1] - parameter_offsets[id]
            );
        }

        std::span<const double>
            parameter_block(std::size_t id) const && = delete;
    };

} // namespace invergent