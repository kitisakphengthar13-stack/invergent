#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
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

        // Converts forward model outputs into the residuals required by Ceres.
        template<typename Model>
        struct ModelAdapter {
            const Model& model;
            std::span<const double> target;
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
     * @brief Defines an inverse problem using parameter and model blocks.
     *
     * Owns the problem definition, initial values, targets and model callables.
     * Optimization is performed separately by solve().
     */
    class Problem {
    public:
        /**
         * @brief Registers a parameter block.
         * @return Identifier used to associate the block with models.
         */
        ParameterId add_parameters(Parameters parameters);

        /**
         * @brief Registers a forward model and its target values.
         *
         * The model receives parameter blocks in the specified order
         * and must write every component of the output.
         *
         * Models are copied or moved into the problem. Any references
         * captured by the model must remain valid during evaluation.
         */
        template<Diff Method = Diff::Automatic, typename Model>
        void add_model(
            std::vector<ParameterId> parameters,
            std::vector<double> target,
            Model&& model
        ) {
            validate_model(parameters, target);

            using ModelType = std::decay_t<Model>;
            using Adapter = detail::ModelAdapter<ModelType>;

            auto stored_model = std::make_shared<const ModelType>(
                std::forward<Model>(model)
            );

            ModelBlock block;

            block.parameters = std::move(parameters);
            block.target = std::move(target);

            block.create_cost =
                [stored_model](
                    std::span<const double> values,
                    detail::EvaluationFailure& failure
                    ) -> std::unique_ptr<ceres::DynamicCostFunction> {

                        Adapter adapter{
                            *stored_model,
                            values,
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

            models_.push_back(std::move(block));
        }

    private:
        struct ModelBlock {
            std::vector<ParameterId> parameters;
            std::vector<double> target;

            // Creates a native cost function for the current solve.
            std::function<
                std::unique_ptr<ceres::DynamicCostFunction>(
                    std::span<const double>,
                    detail::EvaluationFailure&
                )
            > create_cost;

            // Evaluates predictions without numerical differentiation.
            std::function<
                bool(
                    const double* const*,
                    std::span<double>
                    )
            > predict;
        };

        std::vector<Parameters> parameters_;
        std::vector<ModelBlock> models_;

        void validate_model(
            const std::vector<ParameterId>& parameters,
            const std::vector<double>& target
        ) const;

        friend Result solve(
            const Problem& problem,
            const SolverOptions& options
        );
    };

} // namespace invergent