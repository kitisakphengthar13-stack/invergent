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
        Numeric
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

    } // namespace detail

    /**
     * @brief Defines an inverse problem using parameter and residual blocks.
     *
     * Owns parameter definitions, observation models, regularization
     * models and their objective configurations.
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

    private:
        struct ModelBlock {
            std::vector<ParameterId> parameters;
            std::vector<double> target;

            std::optional<RobustLoss> loss;

            // Creates a native cost function for the current solve.
            std::function<
                std::unique_ptr<ceres::DynamicCostFunction>(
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

        std::vector<Parameters> parameters_;
        std::vector<ModelBlock> models_;
        std::vector<ModelBlock> regularizers_;

        void validate_model(
            const std::vector<ParameterId>& parameters,
            const std::vector<double>& target,
            const ModelOptions& options
        ) const;

        // Both observation and regularization blocks use the same
        // differentiation and residual evaluation implementation.
        template<Diff Method, typename Model>
        ModelBlock make_block(
            std::vector<ParameterId> parameters,
            std::vector<double> target,
            Model&& model,
            ModelOptions options
        ) {
            validate_model(parameters, target, options);

            using ModelType = std::decay_t<Model>;
            using Adapter = detail::ModelAdapter<ModelType>;

            auto stored_model = std::make_shared<const ModelType>(
                std::forward<Model>(model)
            );

            // Precompute square roots so weights are not repeatedly
            // transformed during residual and Jacobian evaluation.
            auto sqrt_weights = std::move(options.weights);

            for (double& weight : sqrt_weights) {
                weight = std::sqrt(weight);
            }

            ModelBlock block;

            block.parameters = std::move(parameters);
            block.target = std::move(target);
            block.loss = options.loss;

            block.create_cost =
                [stored_model, sqrt_weights = std::move(sqrt_weights)](
                    std::span<const double> values,
                    detail::EvaluationFailure& failure
                    ) -> std::unique_ptr<ceres::DynamicCostFunction> {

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
                };

            block.predict =
                [stored_model](
                    const double* const* parameters,
                    std::span<double> output
                    ) {
                        return (*stored_model)(parameters, output);
                };

            return block;
        }

        friend Result solve(
            const Problem& problem,
            const SolverOptions& options
        );
    };

} // namespace invergent