#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace invergent {

    enum class RankMethod {
        DenseSVD,
        SparseQR
    };

    struct UncertaintyOptions {
        // Variance for positive-weight observations: noise_variance / weight.
        // Unset: estimate the common variance from weighted residuals.
        std::optional<double> noise_variance;
    };

    struct AnalysisOptions {
        RankMethod rank_method = RankMethod::DenseSVD;

        // Relative threshold for SVD.
        std::optional<double> relative_rank_threshold;

        // Absolute pivot threshold for sparse QR.
        std::optional<double> sparse_pivot_threshold;

        bool compute_null_space = false;

        std::optional<UncertaintyOptions> uncertainty;
    };

    // Compressed sparse row representation.
    struct SparseJacobian {
        std::size_t rows = 0;
        std::size_t columns = 0;

        std::vector<int> row_offsets;
        std::vector<int> column_indices;
        std::vector<double> values;
    };

    struct UncertaintyResult {
        double noise_variance;
        std::size_t degrees_of_freedom;

        // Matrices are row-major in free parameter order.
        std::vector<double> covariance;
        std::vector<double> variances;
        std::vector<double> standard_errors;
        std::optional<std::vector<double>> correlation;
    };

    struct AnalysisResult {
        RankMethod rank_method = RankMethod::DenseSVD;

        // Indices into Result::parameters.
        std::vector<std::size_t> free_parameter_indices;

        SparseJacobian raw_jacobian;
        SparseJacobian weighted_jacobian;

        std::vector<double> raw_sensitivity;
        std::vector<double> weighted_sensitivity;

        std::optional<std::size_t> rank;
        std::optional<std::size_t> nullity;

        std::optional<std::vector<double>> singular_values;
        std::optional<double> condition_number;

        // Row-major matrix: free parameter count x nullity.
        std::optional<std::vector<double>> null_space;

        std::optional<UncertaintyResult> uncertainty;

        std::string message;
        std::string uncertainty_message;
    };

} // namespace invergent