#pragma once

#include <span>
#include <invergent/analysis.hpp>

namespace invergent::detail {

    void validate_analysis_options(
        const AnalysisOptions& options
    );

    bool analyze(
        AnalysisResult& result,
        std::span<const double> sqrt_weights,
        std::span<const double> residuals,
        const AnalysisOptions& options,
        const std::string& uncertainty_blocker
    );

} // namespace invergent::detail