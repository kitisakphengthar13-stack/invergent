#pragma once

#include <optional>
#include <string>

namespace invergent {

    /** @brief Native linear solver selection. */
    enum class LinearSolver {
        DenseQR,
        SparseNormalCholesky
    };

    /** @brief Execution backend for numerical linear algebra. */
    enum class Backend {
        CPU,
        CUDA
    };

    /** @brief CUDA build support and runtime device availability. */
    struct CudaStatus {
        bool build_enabled = false;

        // Unset when device enumeration is unavailable or fails.
        std::optional<int> device_count;

        // Empty when runtime device enumeration succeeds.
        std::string error;

        [[nodiscard]] bool available() const noexcept {
            return build_enabled &&
                device_count.value_or(0) > 0 &&
                error.empty();
        }
    };

    /**
     * @brief Queries CUDA build support and visible runtime devices.
     *
     * Availability does not guarantee successful GPU computation.
     */
    [[nodiscard]] CudaStatus cuda_status();

} // namespace invergent