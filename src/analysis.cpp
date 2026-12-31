#include "analysis_internal.hpp"

#include <Eigen/Core>
#include <Eigen/SVD>
#include <Eigen/SparseQR>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace invergent::detail {
    namespace {

        using Matrix = Eigen::MatrixXd;
        using Index = Eigen::Index;

        std::vector<double> row_major(const Matrix& matrix) {
            std::vector<double> values;

            values.reserve(
                static_cast<std::size_t>(matrix.size())
            );

            for (Index row = 0; row < matrix.rows(); ++row) {
                for (Index col = 0; col < matrix.cols(); ++col) {
                    values.push_back(matrix(row, col));
                }
            }

            return values;
        }

        std::optional<double> noise_variance(
            AnalysisResult& result,
            std::span<const double> sqrt_weights,
            std::span<const double> residuals,
            const AnalysisOptions& options,
            const std::string& uncertainty_blocker
        ) {
            if (!options.uncertainty) {
                return std::nullopt;
            }

            if (!uncertainty_blocker.empty()) {
                result.uncertainty_message = uncertainty_blocker;
                return std::nullopt;
            }

            const auto columns = result.raw_jacobian.columns;

            if (columns == 0) {
                result.uncertainty_message =
                    "There are no free parameters.";
                return std::nullopt;
            }

            if (*result.rank != columns) {
                result.uncertainty_message =
                    "The weighted observation Jacobian is rank-deficient.";
                return std::nullopt;
            }

            if (options.uncertainty->noise_variance) {
                return options.uncertainty->noise_variance;
            }

            const auto observations = static_cast<std::size_t>(
                std::count_if(
                    sqrt_weights.begin(),
                    sqrt_weights.end(),
                    [](double weight) {
                        return weight > 0.0;
                    }
                )
                );

            if (observations <= columns) {
                result.uncertainty_message =
                    "Insufficient residual degrees of freedom "
                    "to estimate noise variance.";
                return std::nullopt;
            }

            double norm = 0.0;

            for (std::size_t i = 0; i < residuals.size(); ++i) {
                norm = std::hypot(
                    norm,
                    sqrt_weights[i] * residuals[i]
                );
            }

            const auto degrees_of_freedom =
                observations - columns;

            const double scale = norm / std::sqrt(
                static_cast<double>(degrees_of_freedom)
            );

            const double variance = scale * scale;

            if (!std::isfinite(variance)) {
                result.uncertainty_message =
                    "Estimated noise variance is non-finite.";
                return std::nullopt;
            }

            return variance;
        }

        void store_uncertainty(
            AnalysisResult& result,
            const Matrix& covariance,
            double variance,
            std::span<const double> sqrt_weights
        ) {
            if (!covariance.allFinite()) {
                result.uncertainty_message =
                    "Covariance contains non-finite values.";
                return;
            }

            const auto columns = result.raw_jacobian.columns;

            const auto observations = static_cast<std::size_t>(
                std::count_if(
                    sqrt_weights.begin(),
                    sqrt_weights.end(),
                    [](double weight) {
                        return weight > 0.0;
                    }
                )
                );

            UncertaintyResult uncertainty{
                .noise_variance = variance,
                .degrees_of_freedom = observations - columns
            };

            uncertainty.covariance = row_major(covariance);

            uncertainty.variances.reserve(columns);
            uncertainty.standard_errors.reserve(columns);

            for (Index i = 0; i < covariance.rows(); ++i) {
                const double value = covariance(i, i);

                uncertainty.variances.push_back(value);
                uncertainty.standard_errors.push_back(
                    std::sqrt(value)
                );
            }

            const bool positive_variances = std::all_of(
                uncertainty.standard_errors.begin(),
                uncertainty.standard_errors.end(),
                [](double value) {
                    return value > 0.0;
                }
            );

            // Correlation is undefined for zero-variance coordinates.
            if (positive_variances) {
                Matrix correlation(
                    covariance.rows(),
                    covariance.cols()
                );

                for (Index row = 0; row < covariance.rows(); ++row) {
                    for (Index col = 0; col < covariance.cols(); ++col) {
                        correlation(row, col) =
                            covariance(row, col) /
                            uncertainty.standard_errors[row] /
                            uncertainty.standard_errors[col];
                    }
                }

                uncertainty.correlation = row_major(correlation);
            }

            result.uncertainty = std::move(uncertainty);
        }

    } // namespace

    void validate_analysis_options(
        const AnalysisOptions& options
    ) {
        switch (options.rank_method) {
        case RankMethod::DenseSVD:
            if (options.sparse_pivot_threshold) {
                throw std::invalid_argument(
                    "Sparse pivot threshold requires SparseQR."
                );
            }
            break;

        case RankMethod::SparseQR:
            if (options.relative_rank_threshold) {
                throw std::invalid_argument(
                    "Relative rank threshold requires DenseSVD."
                );
            }

            if (options.compute_null_space) {
                throw std::invalid_argument(
                    "Orthonormal null-space analysis requires DenseSVD."
                );
            }
            break;

        default:
            throw std::invalid_argument(
                "Invalid rank analysis method."
            );
        }

        if (options.relative_rank_threshold &&
            (!std::isfinite(*options.relative_rank_threshold) ||
                *options.relative_rank_threshold <= 0.0)) {
            throw std::invalid_argument(
                "Relative rank threshold must be finite and positive."
            );
        }

        if (options.sparse_pivot_threshold &&
            (!std::isfinite(*options.sparse_pivot_threshold) ||
                *options.sparse_pivot_threshold <= 0.0)) {
            throw std::invalid_argument(
                "Sparse pivot threshold must be finite and positive."
            );
        }

        if (options.uncertainty &&
            options.uncertainty->noise_variance &&
            (!std::isfinite(*options.uncertainty->noise_variance) ||
                *options.uncertainty->noise_variance <= 0.0)) {
            throw std::invalid_argument(
                "Noise variance must be finite and positive."
            );
        }
    }

    bool analyze(
        AnalysisResult& result,
        std::span<const double> sqrt_weights,
        std::span<const double> residuals,
        const AnalysisOptions& options,
        const std::string& uncertainty_blocker
    ) {
        result.rank_method = options.rank_method;

        const auto& raw = result.raw_jacobian;
        auto& weighted = result.weighted_jacobian;

        weighted = raw;

        result.raw_sensitivity.assign(raw.columns, 0.0);
        result.weighted_sensitivity.assign(raw.columns, 0.0);

        // Apply sqrt(weight) to each observation Jacobian row.
        for (std::size_t row = 0; row < raw.rows; ++row) {
            for (int k = raw.row_offsets[row];
                k < raw.row_offsets[row + 1]; ++k) {

                const int col = raw.column_indices[k];
                const double value = raw.values[k];

                weighted.values[k] = value * sqrt_weights[row];

                if (!std::isfinite(weighted.values[k])) {
                    result.message =
                        "Weighted Jacobian contains non-finite values.";
                    return false;
                }

                result.raw_sensitivity[col] = std::hypot(
                    result.raw_sensitivity[col],
                    value
                );

                result.weighted_sensitivity[col] = std::hypot(
                    result.weighted_sensitivity[col],
                    weighted.values[k]
                );
            }
        }

        const auto rows = static_cast<Index>(raw.rows);
        const auto columns = static_cast<Index>(raw.columns);

        if (columns == 0) {
            result.rank = 0;
            result.nullity = 0;

            if (options.rank_method == RankMethod::DenseSVD) {
                result.singular_values.emplace();
            }

            if (options.compute_null_space) {
                result.null_space.emplace();
            }

            if (options.uncertainty) {
                result.uncertainty_message =
                    "There are no free parameters.";
            }

            return true;
        }

        if (options.rank_method == RankMethod::DenseSVD) {
            Matrix jacobian = Matrix::Zero(rows, columns);

            for (Index row = 0; row < rows; ++row) {
                for (int k = weighted.row_offsets[row];
                    k < weighted.row_offsets[row + 1]; ++k) {

                    jacobian(
                        row,
                        weighted.column_indices[k]
                    ) = weighted.values[k];
                }
            }

            const auto evaluate_svd = [&](auto& svd) {
                if (svd.info() != Eigen::Success) {
                    result.message =
                        "Eigen JacobiSVD failed. ComputationInfo: " +
                        std::to_string(
                            static_cast<int>(svd.info())
                        );
                    return;
                }

                if (options.relative_rank_threshold) {
                    svd.setThreshold(
                        *options.relative_rank_threshold
                    );
                }

                const auto& singular = svd.singularValues();
                const Index rank = svd.rank();

                result.rank = static_cast<std::size_t>(rank);
                result.nullity = static_cast<std::size_t>(
                    columns - rank
                    );

                result.singular_values = std::vector<double>(
                    singular.data(),
                    singular.data() + singular.size()
                );

                result.condition_number = rank < columns
                    ? std::numeric_limits<double>::infinity()
                    : singular[0] / singular[columns - 1];

                if (options.compute_null_space) {
                    result.null_space = row_major(
                        svd.matrixV().rightCols(columns - rank)
                    );
                }

                const auto variance = noise_variance(
                    result,
                    sqrt_weights,
                    residuals,
                    options,
                    uncertainty_blocker
                );

                if (variance) {
                    const Eigen::VectorXd scales =
                        (std::sqrt(*variance) /
                            singular.array()).matrix();

                    const Matrix factor =
                        svd.matrixV() * scales.asDiagonal();

                    const Matrix covariance =
                        factor * factor.transpose();

                    store_uncertainty(
                        result,
                        covariance,
                        *variance,
                        sqrt_weights
                    );
                }
                };

            const bool needs_vectors =
                options.compute_null_space ||
                (options.uncertainty &&
                    uncertainty_blocker.empty() &&
                    rows >= columns);

            if (needs_vectors) {
                Eigen::JacobiSVD<Matrix, Eigen::ComputeFullV>
                    svd(jacobian);

                evaluate_svd(svd);
            }
            else {
                Eigen::JacobiSVD<Matrix> svd(jacobian);

                evaluate_svd(svd);
            }
        }
        else {
            using SparseMatrix = Eigen::SparseMatrix<double>;
            using Triplet = Eigen::Triplet<double>;

            std::vector<Triplet> entries;
            entries.reserve(weighted.values.size());

            int effective_rows = 0;

            // Zero rows contribute no information to rank or covariance.
            // Eigen SparseQR can reject structurally empty rows.
            // Preserve all original rows in the returned Jacobian.
            for (Index row = 0; row < rows; ++row) {
                bool nonzero = false;

                for (int k = weighted.row_offsets[row];
                    k < weighted.row_offsets[row + 1]; ++k) {

                    if (weighted.values[k] == 0.0) {
                        continue;
                    }

                    entries.emplace_back(
                        effective_rows,
                        weighted.column_indices[k],
                        weighted.values[k]
                    );

                    nonzero = true;
                }

                if (nonzero) {
                    ++effective_rows;
                }
            }

            if (effective_rows == 0) {
                result.rank = 0;
                result.nullity = raw.columns;

                if (options.uncertainty) {
                    result.uncertainty_message =
                        "The weighted observation Jacobian is rank-deficient.";
                }

                return true;
            }

            SparseMatrix jacobian(effective_rows, columns);

            jacobian.setFromTriplets(
                entries.begin(),
                entries.end()
            );

            jacobian.makeCompressed();

            Eigen::SparseQR<
                SparseMatrix,
                Eigen::COLAMDOrdering<int>
            > qr;

            if (options.sparse_pivot_threshold) {
                qr.setPivotThreshold(
                    *options.sparse_pivot_threshold
                );
            }

            qr.compute(jacobian);

            if (qr.info() != Eigen::Success) {
                result.message =
                    "Eigen SparseQR failed: " +
                    qr.lastErrorMessage();

                return true;
            }

            result.rank = static_cast<std::size_t>(qr.rank());
            result.nullity = raw.columns - *result.rank;

            const auto variance = noise_variance(
                result,
                sqrt_weights,
                residuals,
                options,
                uncertainty_blocker
            );

            if (variance) {
                const Matrix triangular(
                    qr.matrixR().topLeftCorner(columns, columns)
                );

                const Matrix scaled_identity =
                    std::sqrt(*variance) *
                    Matrix::Identity(columns, columns);

                const Matrix inverse =
                    triangular.triangularView<Eigen::Upper>().solve(
                        scaled_identity
                    );

                const Matrix factor =
                    qr.colsPermutation() * inverse;

                const Matrix covariance =
                    factor * factor.transpose();

                store_uncertainty(
                    result,
                    covariance,
                    *variance,
                    sqrt_weights
                );
            }
        }

        return true;
    }

} // namespace invergent::detail