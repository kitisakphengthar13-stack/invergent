#include <invergent/problem.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace invergent {

    ParameterId Problem::add_parameters(Parameters parameters) {
        const auto size = parameters.initial.size();
        constexpr auto max_size =
            static_cast<std::size_t>(std::numeric_limits<int>::max());

        // Ceres parameter block dimensions are represented as int.
        if (size == 0 || size > max_size) {
            throw std::invalid_argument("Invalid parameter block size.");
        }

        if ((!parameters.lower.empty() &&
            parameters.lower.size() != size) ||
            (!parameters.upper.empty() &&
                parameters.upper.size() != size)) {
            throw std::invalid_argument(
                "Bound dimensions must match parameter dimensions."
            );
        }

        const double infinity =
            std::numeric_limits<double>::infinity();

        for (std::size_t i = 0; i < size; ++i) {
            const double value = parameters.initial[i];

            const double lower = parameters.lower.empty()
                ? -infinity : parameters.lower[i];

            const double upper = parameters.upper.empty()
                ? infinity : parameters.upper[i];

            if (!std::isfinite(value) ||
                !(lower <= value && value <= upper)) {
                throw std::invalid_argument(
                    "Initial parameters must be finite and within bounds."
                );
            }
        }

        for (const auto index : parameters.fixed_indices) {
            if (index >= size) {
                throw std::invalid_argument(
                    "Fixed parameter index is out of range."
                );
            }
        }

        const ParameterId id = parameters_.size();

        parameters_.push_back(std::move(parameters));

        return id;
    }

    void Problem::validate_model(
        const std::vector<ParameterId>& parameters,
        const std::vector<double>& target,
        const ModelOptions& options
    ) const {
        constexpr auto max_size =
            static_cast<std::size_t>(std::numeric_limits<int>::max());

        if (parameters.empty() || parameters.size() > max_size) {
            throw std::invalid_argument(
                "Invalid number of model parameter blocks."
            );
        }

        if (target.empty() || target.size() > max_size) {
            throw std::invalid_argument("Invalid target size.");
        }

        std::unordered_set<ParameterId> registered;

        for (const auto id : parameters) {
            if (id >= parameters_.size()) {
                throw std::invalid_argument(
                    "Model references an invalid parameter block."
                );
            }

            if (!registered.insert(id).second) {
                throw std::invalid_argument(
                    "Duplicate parameter block in model."
                );
            }
        }

        for (const double value : target) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument(
                    "Target values must be finite."
                );
            }
        }

        if (!options.weights.empty() &&
            options.weights.size() != target.size()) {
            throw std::invalid_argument(
                "Weight dimensions must match target dimensions."
            );
        }

        for (const double weight : options.weights) {
            if (!std::isfinite(weight) || weight < 0.0) {
                throw std::invalid_argument(
                    "Weights must be finite and non-negative."
                );
            }
        }

        if (options.loss) {
            const double scale = options.loss->scale;
            const double squared_scale = scale * scale;

            if (!std::isfinite(scale) || scale <= 0.0 ||
                !std::isfinite(squared_scale) || squared_scale <= 0.0) {
                throw std::invalid_argument(
                    "Robust loss scale and its square must be finite and positive."
                );
            }

            switch (options.loss->type) {
            case Loss::Huber:
                break;

            case Loss::SoftL1:
            case Loss::Cauchy:
                if (!std::isfinite(1.0 / squared_scale)) {
                    throw std::invalid_argument(
                        "Robust loss scale is too small."
                    );
                }
                break;

            case Loss::Tukey:
                if (!std::isfinite(2.0 / squared_scale)) {
                    throw std::invalid_argument(
                        "Robust loss scale is too small."
                    );
                }
                break;

            default:
                throw std::invalid_argument(
                    "Invalid robust loss function."
                );
            }
        }
    }

} // namespace invergent