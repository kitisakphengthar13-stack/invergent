#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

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

        /**
         * @brief Returns the estimated values of a parameter block.
         */
        [[nodiscard]] std::span<const double>
            parameter_block(std::size_t id) const {
            if (parameter_offsets.empty() ||
                id >= parameter_offsets.size() - 1) {
                throw std::out_of_range("Invalid parameter block ID.");
            }

            return std::span<const double>(parameters).subspan(
                parameter_offsets[id],
                parameter_offsets[id + 1] - parameter_offsets[id]
            );
        }
    };

} // namespace invergent