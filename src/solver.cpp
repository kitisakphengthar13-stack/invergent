#include <invergent/solver.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <ceres/ceres.h>
#include <string>
#include <memory>

#ifdef INVERGENT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace invergent {

    CudaStatus cuda_status() {
        CudaStatus result;

#ifdef INVERGENT_ENABLE_CUDA
        result.build_enabled = true;

        int device_count = 0;

        const cudaError_t status =
            cudaGetDeviceCount(&device_count);

        if (status != cudaSuccess) {
            result.error =
                std::string("cudaGetDeviceCount: ") +
                cudaGetErrorName(status) + ": " +
                cudaGetErrorString(status);

            return result;
        }

        result.device_count = device_count;

        if (device_count == 0) {
            result.error =
                "No CUDA-capable device is available.";
        }
#else
        result.error =
            "Invergent was built without CUDA support.";
#endif

        return result;
    }

    Result solve(
        const Problem& problem,
        const SolverOptions& options
    ) {
        if (problem.models_.empty()) {
            throw std::invalid_argument(
                "The inverse problem contains no model blocks."
            );
        }

        std::size_t target_count = 0;

        for (const auto& model : problem.models_) {
            target_count += model.target.size();
        }

        if (!options.target_tolerances.empty() &&
            options.target_tolerances.size() != target_count) {
            throw std::invalid_argument(
                "Target tolerances must match the total output size."
            );
        }

        for (const double tolerance : options.target_tolerances) {
            if (!std::isfinite(tolerance) || tolerance < 0.0) {
                throw std::invalid_argument(
                    "Target tolerances must be finite and non-negative."
                );
            }
        }

        // Preserve the initial values stored in Problem.
        // Complete the working storage before registering native pointers.
        std::vector<std::vector<double>> working;

        working.reserve(problem.parameters_.size());

        for (const auto& parameters : problem.parameters_) {
            working.push_back(parameters.initial);
        }

        detail::EvaluationFailure failure;
        ceres::Problem native;

        // Register parameter blocks and their constraints.
        for (std::size_t id = 0; id < working.size(); ++id) {
            const auto& definition = problem.parameters_[id];
            auto& values = working[id];

            native.AddParameterBlock(
                values.data(),
                static_cast<int>(values.size())
            );

            std::vector<int> fixed;

            for (const auto index : definition.fixed_indices) {
                fixed.push_back(static_cast<int>(index));
            }

            for (std::size_t i = 0; i < values.size(); ++i) {
                const auto index = static_cast<int>(i);

                const bool has_lower =
                    !definition.lower.empty() &&
                    std::isfinite(definition.lower[i]);

                const bool has_upper =
                    !definition.upper.empty() &&
                    std::isfinite(definition.upper[i]);

                // Equal bounds represent a fixed coordinate.
                if (has_lower && has_upper &&
                    definition.lower[i] == definition.upper[i]) {
                    fixed.push_back(index);
                    continue;
                }

                if (has_lower) {
                    native.SetParameterLowerBound(
                        values.data(),
                        index,
                        definition.lower[i]
                    );
                }

                if (has_upper) {
                    native.SetParameterUpperBound(
                        values.data(),
                        index,
                        definition.upper[i]
                    );
                }
            }

            std::sort(fixed.begin(), fixed.end());

            fixed.erase(
                std::unique(fixed.begin(), fixed.end()),
                fixed.end()
            );

            if (fixed.size() == values.size()) {
                native.SetParameterBlockConstant(values.data());
            }
            else if (!fixed.empty()) {
                native.SetManifold(
                    values.data(),
                    new ceres::SubsetManifold(
                        static_cast<int>(values.size()),
                        fixed
                    )
                );
            }
        }

        // Preserve the dependencies of observation and regularization blocks.
        const auto register_block = [&](const auto& model) {
            auto cost = model.create_cost(model.target, failure);

            std::vector<double*> parameter_blocks;
            parameter_blocks.reserve(model.parameters.size());

            for (const auto id : model.parameters) {
                cost->AddParameterBlock(
                    static_cast<int>(working[id].size())
                );

                parameter_blocks.push_back(working[id].data());
            }

            cost->SetNumResiduals(
                static_cast<int>(model.target.size())
            );

            std::unique_ptr<ceres::LossFunction> loss;

            if (model.loss) {
                const double scale = model.loss->scale;

                switch (model.loss->type) {
                case Loss::Huber:
                    loss = std::make_unique<ceres::HuberLoss>(scale);
                    break;

                case Loss::SoftL1:
                    loss = std::make_unique<ceres::SoftLOneLoss>(scale);
                    break;

                case Loss::Cauchy:
                    loss = std::make_unique<ceres::CauchyLoss>(scale);
                    break;

                case Loss::Tukey:
                    loss = std::make_unique<ceres::TukeyLoss>(scale);
                    break;
                }
            }

            native.AddResidualBlock(
                cost.get(),
                loss.get(),
                parameter_blocks
            );

            // The native Ceres Problem owns registered cost and loss functions.
            cost.release();
            loss.release();
            };

        for (const auto& model : problem.models_) {
            register_block(model);
        }

        for (const auto& regularizer : problem.regularizers_) {
            register_block(regularizer);
        }

        ceres::Solver::Options settings;

        switch (options.backend) {
        case Backend::CPU:
            break;

        case Backend::CUDA:
#ifndef INVERGENT_ENABLE_CUDA
            throw std::invalid_argument(
                "Invergent was built without CUDA support."
            );
#endif
            break;

        default:
            throw std::invalid_argument("Invalid execution backend.");
        }

        const bool use_cuda = options.backend == Backend::CUDA;

        // Select the native solver and its linear algebra implementation.
        switch (options.linear_solver) {
        case LinearSolver::DenseQR:
            settings.linear_solver_type = ceres::DENSE_QR;

            settings.dense_linear_algebra_library_type =
                use_cuda ? ceres::CUDA : ceres::EIGEN;

            break;

        case LinearSolver::SparseNormalCholesky:
            settings.linear_solver_type =
                ceres::SPARSE_NORMAL_CHOLESKY;

            settings.sparse_linear_algebra_library_type =
                use_cuda ? ceres::CUDA_SPARSE : ceres::EIGEN_SPARSE;

            break;

        default:
            throw std::invalid_argument("Invalid linear solver.");
        }

        if (options.max_iterations) {
            settings.max_num_iterations = *options.max_iterations;
        }

        if (options.num_threads) {
            settings.num_threads = *options.num_threads;
        }

        if (options.function_tolerance) {
            settings.function_tolerance = *options.function_tolerance;
        }

        if (options.parameter_tolerance) {
            settings.parameter_tolerance = *options.parameter_tolerance;
        }

        if (options.gradient_tolerance) {
            settings.gradient_tolerance = *options.gradient_tolerance;
        }

        std::string validation_error;

        if (!settings.IsValid(&validation_error)) {
            throw std::invalid_argument(validation_error);
        }

        ceres::Solver::Summary summary;

        // Validate CUDA runtime availability before native execution.
        if (use_cuda) {
            const auto status = cuda_status();

            if (!status.available()) {
                throw std::runtime_error(status.error);
            }
        }

        // This is the only native solver invocation used by both public APIs.
        ceres::Solve(settings, &native, &summary);

        // Re-throw original user callback exceptions outside the native solver.
        if (failure.exception) {
            std::rethrow_exception(failure.exception);
        }

        Result result;

        result.converged =
            summary.termination_type == ceres::CONVERGENCE;

        result.solution_usable = summary.IsSolutionUsable();

        result.termination =
            ceres::TerminationTypeToString(summary.termination_type);

        result.message = summary.message;

        result.requested_backend = options.backend;
        result.requested_linear_solver = options.linear_solver;

        if (summary.num_linear_solves >= 0) {
            result.num_linear_solves = summary.num_linear_solves;
        }

        // A configured solver does not imply that a linear solve occurred.
        if (summary.num_linear_solves > 0) {
            result.linear_solver_used =
                ceres::LinearSolverTypeToString(
                    summary.linear_solver_type_used
                );

            switch (summary.linear_solver_type_used) {
            case ceres::DENSE_QR:
                result.linear_algebra_library =
                    ceres::DenseLinearAlgebraLibraryTypeToString(
                        summary.dense_linear_algebra_library_type
                    );
                break;

            case ceres::SPARSE_NORMAL_CHOLESKY:
                result.linear_algebra_library =
                    ceres::SparseLinearAlgebraLibraryTypeToString(
                        summary.sparse_linear_algebra_library_type
                    );
                break;

            default:
                break;
            }
        }

        // Preserve unavailable native timing statistics as nullopt.
        const auto reported_time =
            [](double seconds) -> std::optional<double> {
            if (std::isfinite(seconds) && seconds >= 0.0) {
                return seconds;
            }

            return std::nullopt;
            };

        result.total_solver_time =
            reported_time(summary.total_time_in_seconds);

        result.linear_solver_time =
            reported_time(summary.linear_solver_time_in_seconds);

        result.residual_evaluation_time =
            reported_time(summary.residual_evaluation_time_in_seconds);

        result.jacobian_evaluation_time =
            reported_time(summary.jacobian_evaluation_time_in_seconds);

        if (!summary.iterations.empty()) {
            result.num_iterations =
                summary.iterations.back().iteration;
        }

        if (std::isfinite(summary.final_cost) &&
            summary.final_cost >= 0.0) {
            result.final_cost = summary.final_cost;
        }

        // Flatten parameters only for the returned result, not the solver.
        result.parameter_offsets.push_back(0);

        for (const auto& values : working) {
            result.parameters.insert(
                result.parameters.end(),
                values.begin(),
                values.end()
            );

            result.parameter_offsets.push_back(
                result.parameters.size()
            );
        }

        if (!result.solution_usable) {
            return result;
        }

        // Re-evaluate forward models at the estimated parameters to
        // obtain actual predictions and unmodified data residuals.
        std::vector<double> predicted(
            target_count,
            std::numeric_limits<double>::quiet_NaN()
        );

        std::vector<double> residuals(target_count);

        std::size_t offset = 0;

        for (const auto& model : problem.models_) {
            std::vector<const double*> parameter_blocks;
            parameter_blocks.reserve(model.parameters.size());

            for (const auto id : model.parameters) {
                parameter_blocks.push_back(working[id].data());
            }

            auto output = std::span<double>(predicted).subspan(
                offset,
                model.target.size()
            );

            if (!model.predict(parameter_blocks.data(), output)) {
                result.evaluation_message =
                    "Final model evaluation returned false.";
                return result;
            }

            for (std::size_t i = 0; i < output.size(); ++i) {
                const double residual = output[i] - model.target[i];

                if (!std::isfinite(output[i]) ||
                    !std::isfinite(residual)) {
                    result.evaluation_message =
                        "Final model output or residual is non-finite.";
                    return result;
                }

                residuals[offset + i] = residual;
            }

            offset += output.size();
        }

        if (!options.target_tolerances.empty()) {
            bool accepted = true;

            for (std::size_t i = 0; i < residuals.size(); ++i) {
                if (std::abs(residuals[i]) >
                    options.target_tolerances[i]) {
                    accepted = false;
                    break;
                }
            }

            result.target_met = accepted;
        }

        result.predicted = std::move(predicted);
        result.residuals = std::move(residuals);

        return result;
    }

} // namespace invergent