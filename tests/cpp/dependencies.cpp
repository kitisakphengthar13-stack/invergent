#include <cmath>
#include <vector>
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <ceres/ceres.h>
#include <nlopt.hpp>

struct Residual {
    template <typename T>
    bool operator()(const T* x, T* residual) const {
        residual[0] = x[0] - T(3.0);
        return true;
    }
};

void test_ceres(const ceres::Solver::Options& options) {
    double x = 0.0;

    ceres::Problem problem;
    problem.AddResidualBlock(
        new ceres::AutoDiffCostFunction<Residual, 1, 1>(new Residual),
        nullptr,
        &x
    );

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    ASSERT_TRUE(summary.IsSolutionUsable()) << summary.BriefReport();
    EXPECT_EQ(summary.linear_solver_type_used, options.linear_solver_type);
    EXPECT_NEAR(x, 3.0, 1e-6);
}

double objective(
    const std::vector<double>& x,
    std::vector<double>& grad,
    void*
) {
    if (!grad.empty()) {
        grad[0] = 2.0 * (x[0] - 3.0);
    }

    return std::pow(x[0] - 3.0, 2);
}

TEST(Dependencies, Eigen) {
    const Eigen::Matrix2d matrix = 2.0 * Eigen::Matrix2d::Identity();
    const Eigen::Vector2d vector(6.0, 6.0);
    const Eigen::Vector2d result = matrix.colPivHouseholderQr().solve(vector);

    EXPECT_TRUE(result.isApprox(Eigen::Vector2d(3.0, 3.0)));
}

TEST(Dependencies, NLopt) {
    nlopt::opt optimizer(nlopt::LD_SLSQP, 1);
    optimizer.set_min_objective(objective, nullptr);
    optimizer.set_xtol_rel(1e-8);

    std::vector<double> x{ 0.0 };
    double minimum;

    optimizer.optimize(x, minimum);

    EXPECT_NEAR(x[0], 3.0, 1e-6);
}

TEST(Dependencies, CeresCPU) {
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;

    test_ceres(options);
}

#ifdef INVERGENT_ENABLE_CUDA

TEST(Dependencies, CeresCUDA) {
    ASSERT_TRUE(ceres::IsDenseLinearAlgebraLibraryTypeAvailable(ceres::CUDA));

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_QR;
    options.dense_linear_algebra_library_type = ceres::CUDA;

    test_ceres(options);
}

TEST(Dependencies, CeresCuDSS) {
    ASSERT_TRUE(ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::CUDA_SPARSE));

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;

    test_ceres(options);
}

#endif