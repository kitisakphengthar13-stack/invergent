#pragma once

#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include <ceres/dynamic_cost_function.h>
#include <ceres/dynamic_autodiff_cost_function.h>
#include <ceres/dynamic_numeric_diff_cost_function.h>

namespace invergent {

    struct Result;
    struct SolverOptions;

    using ParameterId = std::size_t;

    /**
     * @brief Initial parameter values and component-wise constraints.
     *
     * Empty bounds indicate unbounded parameters.
     */
    struct Parameters {
        std::vector<double> initial;
        std::vector<double> lower;
        std::vector<double> upper;
        std::vector<std::size_t> fixed_indices;
    };

    /** @brief Residual differentiation method. */
    enum class Diff {
        Automatic,
        Numeric,
        Analytical
    };

    /** @brief Supported robust loss functions. */
    enum class Loss {
        Huber,
        SoftL1,
        Cauchy,
        Tukey
    };

    /**
     * @brief Robust loss applied to a residual block.
     *
     * Scale is expressed in units of the weighted residual norm.
     */
    struct RobustLoss {
        Loss type;
        double scale;
    };

    /**
     * @brief Objective configuration for a model or regularization block.
     *
     * Empty weights indicate unit weights.
     * An unset loss indicates ordinary squared loss.
     */
    struct ModelOptions {
        std::vector<double> weights;
        std::optional<RobustLoss> loss;
    };

    namespace detail {

        // Preserves exceptions raised inside native solver callbacks.
        // Access is synchronized because Ceres may evaluate models concurrently.
        struct EvaluationFailure {
            std::mutex mutex;
            std::exception_ptr exception;

            void capture() {
                std::lock_guard lock(mutex);

                if (!exception) {
                    exception = std::current_exception();
                }
            }
        };

        // Converts model outputs into weighted residuals required by Ceres.
        template<typename Model>
        struct ModelAdapter {
            const Model& model;
            std::span<const double> target;
            std::span<const double> sqrt_weights;
            EvaluationFailure& failure;

            template<typename T>
            bool operator()(
                T const* const* parameters,
                T* residuals
                ) const {
                try {
                    std::span<T> output(residuals, target.size());

                    // Preserve detection of incomplete model evaluations after weighting.
                    std::fill(
                        output.begin(),
                        output.end(),
                        T(std::numeric_limits<double>::quiet_NaN())
                    );

                    if (!model(parameters, output)) {
                        return false;
                    }

                    for (std::size_t i = 0; i < target.size(); ++i) {
                        output[i] -= T(target[i]);

                        if (!sqrt_weights.empty()) {
                            output[i] *= T(sqrt_weights[i]);
                        }
                    }

                    return true;
                }
                catch (...) {
                    failure.capture();
                    return false;
                }
            }
        };

        /**
         * @brief Native cost function for user-defined analytical Jacobians.
         *
         * The callback produces raw model outputs and ambient Jacobians.
         * Observation weighting is applied before returning values to Ceres.
         */
        template<typename Model>
        class AnalyticalCostFunction final
            : public ceres::DynamicCostFunction {
        public:
            AnalyticalCostFunction(
                const Model& model,
                std::span<const double> target,
                std::span<const double> sqrt_weights,
                EvaluationFailure& failure
            )
                : model_(model),
                target_(target),
                sqrt_weights_(sqrt_weights),
                failure_(failure) {
            }

            bool Evaluate(
                double const* const* parameters,
                double* residuals,
                double** jacobians
            ) const override {
                try {
                    const auto rows = target_.size();
                    const auto& sizes = parameter_block_sizes();

                    const double invalid =
                        std::numeric_limits<double>::quiet_NaN();

                    std::span<double> output(residuals, rows);

                    std::fill(output.begin(), output.end(), invalid);

                    std::vector<std::span<double>> jacobian_blocks;

                    // Expose only Jacobian blocks requested by Ceres.
                    if (jacobians != nullptr) {
                        jacobian_blocks.resize(sizes.size());

                        for (std::size_t i = 0; i < sizes.size(); ++i) {
                            if (jacobians[i] == nullptr) {
                                continue;
                            }

                            const auto columns =
                                static_cast<std::size_t>(sizes[i]);

                            auto& block = jacobian_blocks[i];

                            block = std::span<double>(
                                jacobians[i],
                                rows * columns
                            );

                            std::fill(
                                block.begin(),
                                block.end(),
                                invalid
                            );
                        }
                    }

                    if (!model_(
                        parameters,
                        output,
                        std::span<const std::span<double>>(jacobian_blocks)
                    )) {
                        return false;
                    }

                    // Subtract observations and apply residual weights.
                    for (std::size_t row = 0; row < rows; ++row) {
                        output[row] -= target_[row];

                        if (!sqrt_weights_.empty()) {
                            output[row] *= sqrt_weights_[row];
                        }
                    }

                    // Scale each Jacobian row by the square root of its weight.
                    if (!sqrt_weights_.empty()) {
                        for (std::size_t i = 0;
                            i < jacobian_blocks.size(); ++i) {
                            auto block = jacobian_blocks[i];

                            if (block.empty()) {
                                continue;
                            }

                            const auto columns =
                                static_cast<std::size_t>(sizes[i]);

                            for (std::size_t row = 0; row < rows; ++row) {
                                for (std::size_t col = 0; col < columns; ++col) {
                                    block[row * columns + col] *=
                                        sqrt_weights_[row];
                                }
                            }
                        }
                    }

                    return true;
                }
                catch (...) {
                    failure_.capture();
                    return false;
                }
            }

        private:
            const Model& model_;
            std::span<const double> target_;
            std::span<const double> sqrt_weights_;
            EvaluationFailure& failure_;
        };

    } // namespace detail

    /**
     * @brief Defines an inverse problem using parameter and residual blocks.
     *
     * Owns parameter definitions, observation models, regularization
     * models, nonlinear constraints, and their configurations.
     */
    class Problem {
    public:
        /**
         * @brief Registers a parameter block.
         * @return Identifier used to associate the block with models.
         */
        ParameterId add_parameters(Parameters parameters);

        /**
         * @brief Registers a forward model and its target observations.
         *
         * Models are copied or moved into the problem. Any references
         * captured by the model must remain valid during evaluation.
         */
        template<Diff Method = Diff::Automatic, typename Model>
        void add_model(
            std::vector<ParameterId> parameters,
            std::vector<double> target,
            Model&& model,
            ModelOptions options = {}
        ) {
            models_.push_back(
                make_block<Method>(
                    std::move(parameters),
                    std::move(target),
                    std::forward<Model>(model),
                    std::move(options)
                )
            );
        }

        /**
         * @brief Registers a regularization model and its reference values.
         *
         * Regularization contributes to the objective but is excluded
         * from observation predictions and target acceptance.
         */
        template<Diff Method = Diff::Automatic, typename Model>
        void add_regularization(
            std::vector<ParameterId> parameters,
            std::vector<double> reference,
            Model&& model,
            ModelOptions options = {}
        ) {
            regularizers_.push_back(
                make_block<Method>(
                    std::move(parameters),
                    std::move(reference),
                    std::forward<Model>(model),
                    std::move(options)
                )
            );
        }

        /**
         * @brief Registers a nonlinear equality constraint.
         *
         * The callback evaluates h(x). The constraint requires h(x) = 0.
         * Each tolerance corresponds to one output component.
         */
        template<Diff Method = Diff::Automatic, typename Model>
        void add_equality_constraint(
            std::vector<ParameterId> parameters,
            std::vector<double> tolerances,
            Model&& model
        ) {
            add_constraint<Method>(
                std::move(parameters),
                std::move(tolerances),
                std::forward<Model>(model),
                true
            );
        }

        /**
         * @brief Registers a nonlinear inequality constraint.
         *
         * The callback evaluates g(x). The constraint requires g(x) <= 0.
         * Each tolerance corresponds to one output component.
         */
        template<Diff Method = Diff::Automatic, typename Model>
        void add_inequality_constraint(
            std::vector<ParameterId> parameters,
            std::vector<double> tolerances,
            Model&& model
        ) {
            add_constraint<Method>(
                std::move(parameters),
                std::move(tolerances),
                std::forward<Model>(model),
                false
            );
        }

    private:
        struct ModelBlock {
            std::vector<ParameterId> parameters;
            std::vector<double> target;
            std::vector<double> sqrt_weights;

            std::optional<RobustLoss> loss;

            // Creates a native cost function using the supplied weights.
            std::function<
                std::unique_ptr<ceres::DynamicCostFunction>(
                    std::span<const double>,
                    std::span<const double>,
                    detail::EvaluationFailure&
                )
            > create_cost;

            // Evaluates raw model outputs without weighting.
            std::function<
                bool(
                    const double* const*,
                    std::span<double>
                    )
            > predict;
        };

        struct ConstraintBlock {
            ModelBlock model;
            std::vector<double> tolerances;
            bool equality;
        };

        std::vector<Parameters> parameters_;
        std::vector<ModelBlock> models_;
        std::vector<ModelBlock> regularizers_;
        std::vector<ConstraintBlock> constraints_;

        void validate_model(
            const std::vector<ParameterId>& parameters,
            const std::vector<double>& target,
            const ModelOptions& options
        ) const;

        // Models, regularizers, and constraints share the same
        // differentiation and residual evaluation implementation.
        template<Diff Method, typename Model>
        ModelBlock make_block(
            std::vector<ParameterId> parameters,
            std::vector<double> target,
            Model&& model,
            ModelOptions options
        ) {
            static_assert(
                Method == Diff::Automatic ||
                Method == Diff::Numeric ||
                Method == Diff::Analytical,
                "Unsupported differentiation method."
                );

            validate_model(parameters, target, options);

            using ModelType = std::decay_t<Model>;

            auto stored_model = std::make_shared<const ModelType>(
                std::forward<Model>(model)
            );

            ModelBlock block;

            block.parameters = std::move(parameters);
            block.target = std::move(target);
            block.loss = options.loss;
            block.sqrt_weights = std::move(options.weights);

            for (double& weight : block.sqrt_weights) {
                weight = std::sqrt(weight);
            }

            block.create_cost =
                [stored_model](
                    std::span<const double> values,
                    std::span<const double> sqrt_weights,
                    detail::EvaluationFailure& failure
                    ) -> std::unique_ptr<ceres::DynamicCostFunction> {

                        if constexpr (Method == Diff::Analytical) {
                            return std::make_unique<
                                detail::AnalyticalCostFunction<ModelType>
                            >(
                                *stored_model,
                                values,
                                sqrt_weights,
                                failure
                            );
                        }
                        else {
                            using Adapter = detail::ModelAdapter<ModelType>;

                            Adapter adapter{
                                *stored_model,
                                values,
                                sqrt_weights,
                                failure
                            };

                            if constexpr (Method == Diff::Automatic) {
                                return std::make_unique<
                                    ceres::DynamicAutoDiffCostFunction<Adapter>
                                >(std::make_unique<Adapter>(adapter));
                            }
                            else {
                                return std::make_unique<
                                    ceres::DynamicNumericDiffCostFunction<Adapter>
                                >(std::make_unique<const Adapter>(adapter));
                            }
                        }
                };

            // Final predictions require only raw model outputs.
            block.predict =
                [stored_model](
                    const double* const* parameters,
                    std::span<double> output
                    ) {
                        if constexpr (Method == Diff::Analytical) {
                            return (*stored_model)(
                                parameters,
                                output,
                                std::span<const std::span<double>>{}
                                );
                        }
                        else {
                            return (*stored_model)(parameters, output);
                        }
                };

            return block;
        }

        template<Diff Method, typename Model>
        void add_constraint(
            std::vector<ParameterId> parameters,
            std::vector<double> tolerances,
            Model&& model,
            bool equality
        ) {
            for (const double tolerance : tolerances) {
                if (!std::isfinite(tolerance) || tolerance < 0.0) {
                    throw std::invalid_argument(
                        "Constraint tolerances must be finite and non-negative."
                    );
                }
            }

            std::vector<double> target(tolerances.size(), 0.0);

            auto block = make_block<Method>(
                std::move(parameters),
                std::move(target),
                std::forward<Model>(model),
                {}
            );

            constraints_.push_back({
                std::move(block),
                std::move(tolerances),
                equality
                });
        }

        friend Result solve(
            const Problem& problem,
            const SolverOptions& options
        );
    };

} // namespace invergent