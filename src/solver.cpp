#include <invergent/solver.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <ceres/ceres.h>
#include <string>
#include <memory>
#include <chrono>
#include <new>
#include "analysis_internal.hpp"
#include <ceres/crs_matrix.h>

#ifdef INVERGENT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif

namespace invergent {
    namespace {

        using CoordinateMap =
            std::vector<std::pair<std::size_t, std::size_t>>;

        bool finite_values(std::span<const double> values) {
            return std::all_of(
                values.begin(),
                values.end(),
                [](double value) {
                    return std::isfinite(value);
                }
            );
        }

        void validate_algorithm(nlopt::algorithm algorithm) {
            const auto value = static_cast<int>(algorithm);

            if (value < 0 || value >= NLOPT_NUM_ALGORITHMS) {
                throw std::invalid_argument("Invalid NLopt algorithm.");
            }
        }

        void configure_stopping(
            nlopt::opt& optimizer,
            const NloptOptions& options
        ) {
            if (options.max_evaluations) {
                optimizer.set_maxeval(*options.max_evaluations);
            }

            if (options.max_time) {
                optimizer.set_maxtime(*options.max_time);
            }

            if (options.stop_value) {
                optimizer.set_stopval(*options.stop_value);
            }

            if (options.ftol_rel) {
                optimizer.set_ftol_rel(*options.ftol_rel);
            }

            if (options.ftol_abs) {
                optimizer.set_ftol_abs(*options.ftol_abs);
            }

            if (options.xtol_rel) {
                optimizer.set_xtol_rel(*options.xtol_rel);
            }

            if (options.xtol_abs) {
                optimizer.set_xtol_abs(*options.xtol_abs);
            }
        }

        struct NloptContext {
            ceres::Problem& native;
            detail::EvaluationFailure& failure;

            ceres::Problem::EvaluateOptions evaluation;

            // Each pointer refers to one variable coordinate in working storage.
            std::vector<double*> values;

            nlopt::opt* optimizer = nullptr;
            std::string error;

            void set_parameters(const double* x) const {
                for (std::size_t i = 0; i < values.size(); ++i) {
                    *values[i] = x[i];
                }
            }

            bool evaluate(double& cost, double* gradient) {
                std::vector<double> derivatives;

                if (!native.Evaluate(
                    evaluation,
                    &cost,
                    nullptr,
                    gradient ? &derivatives : nullptr,
                    nullptr
                )) {
                    return false;
                }

                if (!std::isfinite(cost) || cost < 0.0) {
                    return false;
                }

                if (gradient != nullptr) {
                    if (derivatives.size() != values.size()) {
                        throw std::logic_error(
                            "Unexpected Ceres objective gradient dimensions."
                        );
                    }

                    if (!finite_values(derivatives)) {
                        return false;
                    }

                    std::copy(
                        derivatives.begin(),
                        derivatives.end(),
                        gradient
                    );
                }

                return true;
            }

            void stop(const char* message) {
                if (error.empty()) {
                    error = message;
                }

                optimizer->force_stop();
            }

            static double callback(
                unsigned,
                const double* x,
                double* gradient,
                void* data
            ) {
                auto& context = *static_cast<NloptContext*>(data);

                try {
                    context.set_parameters(x);

                    double cost;

                    if (context.evaluate(cost, gradient)) {
                        return cost;
                    }

                    context.stop("Objective evaluation failed.");
                }
                catch (...) {
                    context.failure.capture();
                    context.optimizer->force_stop();
                }

                // Invalid callback result accompanying an explicit forced stop.
                return std::numeric_limits<double>::infinity();
            }
        };

        struct NloptConstraint {
            NloptContext* context;

            std::unique_ptr<ceres::DynamicCostFunction> cost;

            std::vector<const double*> parameters;
            std::vector<CoordinateMap> columns;

            std::vector<double> tolerances;
            bool equality;

            bool evaluate(
                double* output,
                double* gradient,
                std::size_t variable_count
            ) const {
                const auto rows = tolerances.size();

                const double invalid =
                    std::numeric_limits<double>::quiet_NaN();

                std::fill_n(output, rows, invalid);

                if (gradient == nullptr) {
                    return cost->Evaluate(
                        parameters.data(),
                        output,
                        nullptr
                    ) && finite_values(
                        std::span<const double>(output, rows)
                    );
                }

                const auto& sizes = cost->parameter_block_sizes();

                std::vector<std::vector<double>> storage(parameters.size());
                std::vector<double*> jacobians(parameters.size(), nullptr);

                for (std::size_t i = 0; i < parameters.size(); ++i) {
                    if (columns[i].empty()) {
                        continue;
                    }

                    storage[i].resize(
                        rows * static_cast<std::size_t>(sizes[i]),
                        invalid
                    );

                    jacobians[i] = storage[i].data();
                }

                if (!cost->Evaluate(
                    parameters.data(),
                    output,
                    jacobians.data()
                )) {
                    return false;
                }

                if (!finite_values(
                    std::span<const double>(output, rows)
                )) {
                    return false;
                }

                // NLopt expects one dense row-major Jacobian.
                // Coordinates unrelated to this constraint have zero derivative.
                std::fill_n(
                    gradient,
                    rows * variable_count,
                    0.0
                );

                for (std::size_t i = 0; i < storage.size(); ++i) {
                    if (columns[i].empty()) {
                        continue;
                    }

                    if (!finite_values(storage[i])) {
                        return false;
                    }

                    const auto size =
                        static_cast<std::size_t>(sizes[i]);

                    for (std::size_t row = 0; row < rows; ++row) {
                        for (const auto& [local, global] : columns[i]) {
                            gradient[row * variable_count + global] =
                                storage[i][row * size + local];
                        }
                    }
                }

                return true;
            }

            static void callback(
                unsigned m,
                double* output,
                unsigned n,
                const double* x,
                double* gradient,
                void* data
            ) {
                auto& constraint =
                    *static_cast<NloptConstraint*>(data);

                auto& context = *constraint.context;

                try {
                    context.set_parameters(x);

                    if (constraint.evaluate(output, gradient, n)) {
                        return;
                    }

                    context.stop("Nonlinear constraint evaluation failed.");
                }
                catch (...) {
                    context.failure.capture();
                    context.optimizer->force_stop();
                }

                std::fill_n(
                    output,
                    m,
                    std::numeric_limits<double>::infinity()
                );
            }
        };

        Result run_nlopt(
            NloptContext& context,
            std::vector<NloptConstraint>& constraints,
            const std::vector<double>& lower,
            const std::vector<double>& upper,
            const NloptOptions& options
        ) {
            validate_algorithm(options.algorithm);

            if (options.local_algorithm) {
                validate_algorithm(*options.local_algorithm);
            }

            for (const auto& value : {
                options.max_time,
                options.stop_value,
                options.ftol_rel,
                options.ftol_abs,
                options.xtol_rel,
                options.xtol_abs
                }) {
                if (value && !std::isfinite(*value)) {
                    throw std::invalid_argument(
                        "NLopt stopping options must be finite."
                    );
                }
            }

            Result result;

            result.requested_backend = Backend::CPU;

            result.requested_nlopt_algorithm =
                nlopt_algorithm_to_string(
                    static_cast<nlopt_algorithm>(options.algorithm)
                );

            std::vector<double> x;
            x.reserve(context.values.size());

            for (const auto value : context.values) {
                x.push_back(*value);
            }

            if (x.empty()) {
                // There is no optimization to perform, but the objective
                // and nonlinear constraints still require evaluation.
                result.termination = "NO_FREE_PARAMETERS";
                result.message = "All parameter coordinates are fixed.";
            }
            else {
                const bool has_stopping =
                    options.max_evaluations.value_or(0) > 0 ||
                    options.max_time.value_or(0.0) > 0.0 ||
                    options.stop_value.value_or(0.0) > 0.0 ||
                    options.ftol_rel.value_or(0.0) > 0.0 ||
                    options.ftol_abs.value_or(0.0) > 0.0 ||
                    options.xtol_rel.value_or(0.0) > 0.0 ||
                    options.xtol_abs.value_or(0.0) > 0.0;

                if (!has_stopping) {
                    throw std::invalid_argument(
                        "NLopt requires an explicitly enabled stopping criterion."
                    );
                }

                const auto size = static_cast<unsigned>(x.size());

                nlopt::opt optimizer(options.algorithm, size);

                context.optimizer = &optimizer;

                optimizer.set_lower_bounds(lower);
                optimizer.set_upper_bounds(upper);

                configure_stopping(optimizer, options);

                if (options.population) {
                    optimizer.set_population(*options.population);
                }

                if (options.local_algorithm) {
                    nlopt::opt local(*options.local_algorithm, size);

                    configure_stopping(local, options);

                    optimizer.set_local_optimizer(local);
                }

                optimizer.set_min_objective(
                    &NloptContext::callback,
                    &context
                );

                for (auto& constraint : constraints) {
                    if (constraint.equality) {
                        optimizer.add_equality_mconstraint(
                            &NloptConstraint::callback,
                            &constraint,
                            constraint.tolerances
                        );
                    }
                    else {
                        optimizer.add_inequality_mconstraint(
                            &NloptConstraint::callback,
                            &constraint,
                            constraint.tolerances
                        );
                    }
                }

                // Retrieve native result codes without translating numerical
                // termination into generic C++ exceptions.
                optimizer.set_exceptions_enabled(false);

                double minimum =
                    std::numeric_limits<double>::quiet_NaN();

                const auto start = std::chrono::steady_clock::now();

                const auto status = optimizer.optimize(x, minimum);

                const auto end = std::chrono::steady_clock::now();

                context.optimizer = nullptr;

                if (context.failure.exception) {
                    std::rethrow_exception(context.failure.exception);
                }

                result.total_solver_time =
                    std::chrono::duration<double>(end - start).count();

                result.nlopt_result_code =
                    static_cast<int>(status);

                result.num_objective_evaluations =
                    optimizer.get_numevals();

                result.termination = nlopt_result_to_string(
                    static_cast<nlopt_result>(status)
                );

                const char* native_message = optimizer.get_errmsg();

                result.message = native_message && *native_message
                    ? native_message
                    : result.termination;

                if (status == nlopt::OUT_OF_MEMORY) {
                    throw std::bad_alloc();
                }

                if (status == nlopt::INVALID_ARGS) {
                    throw std::invalid_argument(result.message);
                }

                result.converged =
                    status == nlopt::FTOL_REACHED ||
                    status == nlopt::XTOL_REACHED;

                context.set_parameters(x.data());

                if (!context.error.empty()) {
                    result.evaluation_message = context.error;

                    return result;
                }

                // Roundoff-limited termination may retain a usable estimate.
                if (status <= 0 && status != nlopt::ROUNDOFF_LIMITED) {
                    return result;
                }

                if (std::isfinite(minimum) && minimum >= 0.0) {
                    result.final_cost = minimum;
                }

                for (std::size_t i = 0; i < x.size(); ++i) {
                    if (!std::isfinite(x[i]) ||
                        !(lower[i] <= x[i] && x[i] <= upper[i])) {
                        result.evaluation_message =
                            "NLopt returned invalid parameter values.";

                        return result;
                    }
                }
            }

            // Evaluate the actual returned estimate rather than the last
            // candidate visited by the optimizer.
            double final_cost;

            if (!context.evaluate(final_cost, nullptr)) {
                if (context.failure.exception) {
                    std::rethrow_exception(context.failure.exception);
                }

                result.evaluation_message =
                    "Final objective evaluation failed.";

                return result;
            }

            result.final_cost = final_cost;

            if (!constraints.empty()) {
                std::vector<double> values;
                bool satisfied = true;

                for (const auto& constraint : constraints) {
                    const auto offset = values.size();
                    values.resize(offset + constraint.tolerances.size());

                    auto output = std::span<double>(values).subspan(offset);

                    if (!constraint.evaluate(
                        output.data(),
                        nullptr,
                        context.values.size()
                    )) {
                        if (context.failure.exception) {
                            std::rethrow_exception(context.failure.exception);
                        }

                        result.evaluation_message =
                            "Final nonlinear constraint evaluation failed.";

                        return result;
                    }

                    for (std::size_t i = 0; i < output.size(); ++i) {
                        const double violation = constraint.equality
                            ? std::abs(output[i])
                            : output[i];

                        if (violation > constraint.tolerances[i]) {
                            satisfied = false;
                        }
                    }
                }

                result.constraint_values = std::move(values);
                result.constraints_met = satisfied;

                if (!satisfied) {
                    return result;
                }
            }

            result.solution_usable = true;

            return result;
        }

    } // namespace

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
        if (options.analysis) {
            detail::validate_analysis_options(*options.analysis);
        }
        if (problem.models_.empty()) {
            throw std::invalid_argument(
                "The inverse problem contains no model blocks."
            );
        }
        if (!options.nlopt && !problem.constraints_.empty()) {
            throw std::invalid_argument(
                "Nonlinear constraints require an NLopt algorithm."
            );
        }

        if (options.nlopt) {
            if (options.backend != Backend::CPU) {
                throw std::invalid_argument(
                    "NLopt optimization supports the CPU backend only."
                );
            }

            if (options.linear_solver != LinearSolver::DenseQR ||
                options.max_iterations ||
                options.function_tolerance ||
                options.parameter_tolerance ||
                options.gradient_tolerance) {
                throw std::invalid_argument(
                    "Ceres-specific solver options cannot be used with NLopt."
                );
            }

            if (options.num_threads && *options.num_threads <= 0) {
                throw std::invalid_argument(
                    "Evaluation thread count must be positive."
                );
            }
        }

        if (options.nlopt || options.analysis) {
            // Ceres evaluation uses int for aggregate parameter and
            // residual dimensions, not only individual block dimensions.
            constexpr auto max_size =
                static_cast<std::size_t>(std::numeric_limits<int>::max());

            std::size_t parameter_count = 0;

            for (const auto& parameters : problem.parameters_) {
                if (parameters.initial.size() > max_size - parameter_count) {
                    throw std::invalid_argument(
                        "Parameter dimensions exceed the Ceres evaluation limit."
                    );
                }

                parameter_count += parameters.initial.size();
            }

            std::size_t residual_count = 0;

            const auto count_residuals = [&](const auto& models) {
                for (const auto& model : models) {
                    if (model.target.size() > max_size - residual_count) {
                        throw std::invalid_argument(
                            "Residual dimensions exceed the Ceres evaluation limit."
                        );
                    }

                    residual_count += model.target.size();
                }
                };

            count_residuals(problem.models_);
            count_residuals(problem.regularizers_);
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
        std::vector<std::vector<int>> analysis_fixed;

        NloptContext nlopt_context{ native, failure };
        std::vector<CoordinateMap> free_columns(
            options.nlopt ? working.size() : 0
        );

        std::vector<double> nlopt_lower;
        std::vector<double> nlopt_upper;

        if (options.nlopt && options.num_threads) {
            nlopt_context.evaluation.num_threads = *options.num_threads;
        }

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
            
            if (options.analysis) {
                analysis_fixed.push_back(fixed);
            }

            if (options.nlopt && fixed.size() != values.size()) {
                nlopt_context.evaluation.parameter_blocks.push_back(
                    values.data()
                );

                const double infinity =
                    std::numeric_limits<double>::infinity();

                for (std::size_t i = 0; i < values.size(); ++i) {
                    if (std::binary_search(
                        fixed.begin(),
                        fixed.end(),
                        static_cast<int>(i)
                    )) {
                        continue;
                    }

                    free_columns[id].emplace_back(
                        i,
                        nlopt_context.values.size()
                    );

                    nlopt_context.values.push_back(&values[i]);

                    nlopt_lower.push_back(
                        definition.lower.empty()
                        ? -infinity
                        : definition.lower[i]
                    );

                    nlopt_upper.push_back(
                        definition.upper.empty()
                        ? infinity
                        : definition.upper[i]
                    );
                }
            }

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
        const auto register_block = [&](
            const auto& model,
            ceres::Problem& destination,
            bool raw = false
            ) {
                const auto weights = raw
                    ? std::span<const double>{}
                : std::span<const double>(model.sqrt_weights);

                auto cost = model.create_cost(
                    model.target,
                    weights,
                    failure
                );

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

                if (!raw && model.loss) {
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

                destination.AddResidualBlock(
                    cost.get(),
                    loss.get(),
                    parameter_blocks
                );

                // Ceres owns the registered cost and loss functions.
                cost.release();
                loss.release();
            };

        for (const auto& model : problem.models_) {
            register_block(model, native);
        }

        for (const auto& regularizer : problem.regularizers_) {
            register_block(regularizer, native);
        }

        Result result;

        if (options.nlopt) {
            std::vector<NloptConstraint> constraints;

            constraints.reserve(problem.constraints_.size());

            for (const auto& block : problem.constraints_) {
                const auto& model = block.model;

                NloptConstraint constraint{
                   &nlopt_context,
                   model.create_cost(
                       model.target,
                       model.sqrt_weights,
                       failure
                   ),
                   {},
                   {},
                   block.tolerances,
                   block.equality
                };

                for (const auto id : model.parameters) {
                    constraint.cost->AddParameterBlock(
                        static_cast<int>(working[id].size())
                    );

                    constraint.parameters.push_back(
                        working[id].data()
                    );

                    constraint.columns.push_back(
                        free_columns[id]
                    );
                }

                constraint.cost->SetNumResiduals(
                    static_cast<int>(model.target.size())
                );

                constraints.push_back(std::move(constraint));
            }

            result = run_nlopt(
                nlopt_context,
                constraints,
                nlopt_lower,
                nlopt_upper,
                *options.nlopt
            );
        }
        else {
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

        } // End Ceres execution.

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

        if (options.analysis) {
            AnalysisResult analysis;

            auto& jacobian = analysis.raw_jacobian;

            jacobian.rows = target_count;

            ceres::Problem raw_problem;
            ceres::Problem::EvaluateOptions evaluation;

            evaluation.apply_loss_function = false;
            evaluation.num_threads = options.num_threads.value_or(1);

            bool active_bound = false;

            // Register the same parameter coordinates as the optimizer.
            for (std::size_t id = 0; id < working.size(); ++id) {
                auto& values = working[id];

                const auto& definition = problem.parameters_[id];
                const auto& fixed = analysis_fixed[id];

                raw_problem.AddParameterBlock(
                    values.data(),
                    static_cast<int>(values.size())
                );

                if (fixed.size() == values.size()) {
                    raw_problem.SetParameterBlockConstant(values.data());
                    continue;
                }

                if (!fixed.empty()) {
                    raw_problem.SetManifold(
                        values.data(),
                        new ceres::SubsetManifold(
                            static_cast<int>(values.size()),
                            fixed
                        )
                    );
                }

                evaluation.parameter_blocks.push_back(values.data());

                for (std::size_t i = 0; i < values.size(); ++i) {
                    if (std::binary_search(
                        fixed.begin(),
                        fixed.end(),
                        static_cast<int>(i)
                    )) {
                        continue;
                    }

                    analysis.free_parameter_indices.push_back(
                        result.parameter_offsets[id] + i
                    );

                    const bool at_lower =
                        !definition.lower.empty() &&
                        values[i] == definition.lower[i];

                    const bool at_upper =
                        !definition.upper.empty() &&
                        values[i] == definition.upper[i];

                    active_bound =
                        active_bound || at_lower || at_upper;
                }
            }

            jacobian.columns =
                analysis.free_parameter_indices.size();

            std::vector<double> sqrt_weights;
            sqrt_weights.reserve(target_count);

            bool robust_loss = false;

            constexpr auto max_nonzeros = static_cast<std::size_t>(
                std::numeric_limits<int>::max()
                );

            std::size_t structural_nonzeros = 0;

            // Only observation models contribute to data analysis.
            for (const auto& model : problem.models_) {
                robust_loss = robust_loss || model.loss.has_value();

                if (model.sqrt_weights.empty()) {
                    sqrt_weights.insert(
                        sqrt_weights.end(),
                        model.target.size(),
                        1.0
                    );
                }
                else {
                    sqrt_weights.insert(
                        sqrt_weights.end(),
                        model.sqrt_weights.begin(),
                        model.sqrt_weights.end()
                    );
                }

                std::size_t model_columns = 0;

                for (const auto id : model.parameters) {
                    model_columns +=
                        working[id].size() -
                        analysis_fixed[id].size();
                }

                if (model_columns != 0 &&
                    model.target.size() >
                    (max_nonzeros - structural_nonzeros) /
                    model_columns) {

                    result.analysis_message =
                        "Jacobian dimensions exceed the Ceres "
                        "compressed sparse row storage limit.";

                    return result;
                }

                structural_nonzeros +=
                    model.target.size() * model_columns;

                if (jacobian.columns != 0) {
                    register_block(model, raw_problem, true);
                }
            }

            if (jacobian.columns == 0) {
                // A valid observation Jacobian with no free coordinates.
                jacobian.row_offsets.assign(target_count + 1, 0);
            }
            else {
                ceres::CRSMatrix native_jacobian;

                const bool evaluated = raw_problem.Evaluate(
                    evaluation,
                    nullptr,
                    nullptr,
                    nullptr,
                    &native_jacobian
                );

                if (failure.exception) {
                    std::rethrow_exception(failure.exception);
                }

                if (!evaluated) {
                    result.analysis_message =
                        "Ceres observation Jacobian evaluation failed.";

                    return result;
                }

                if (native_jacobian.num_rows !=
                    static_cast<int>(jacobian.rows) ||
                    native_jacobian.num_cols !=
                    static_cast<int>(jacobian.columns)) {

                    result.analysis_message =
                        "Ceres returned unexpected Jacobian dimensions.";

                    return result;
                }

                if (!finite_values(native_jacobian.values)) {
                    result.analysis_message =
                        "Raw Jacobian contains non-finite values.";

                    return result;
                }

                jacobian.row_offsets =
                    std::move(native_jacobian.rows);

                jacobian.column_indices =
                    std::move(native_jacobian.cols);

                jacobian.values =
                    std::move(native_jacobian.values);
            }

            std::string uncertainty_blocker;

            if (options.analysis->uncertainty) {
                if (!problem.constraints_.empty()) {
                    uncertainty_blocker =
                        "Constrained covariance is not implemented.";
                }
                else if (!problem.regularizers_.empty()) {
                    uncertainty_blocker =
                        "Regularized covariance is not implemented.";
                }
                else if (robust_loss) {
                    uncertainty_blocker =
                        "Robust-loss covariance is not implemented.";
                }
                else if (active_bound) {
                    uncertainty_blocker =
                        "An estimated parameter is at an active bound.";
                }
                else if (!result.converged) {
                    uncertainty_blocker =
                        "The optimizer did not report convergence.";
                }
            }

            if (detail::analyze(
                analysis,
                sqrt_weights,
                *result.residuals,
                *options.analysis,
                uncertainty_blocker
            )) {
                result.analysis = std::move(analysis);
            }
            else {
                result.analysis_message = std::move(analysis.message);
            }
        }

        return result;
    }

} // namespace invergent