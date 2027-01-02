#include <invergent/invergent.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

    using namespace invergent;

    using DoubleArray = py::array_t<
        double,
        py::array::c_style | py::array::forcecast
    >;

    DoubleArray numeric_array(py::handle value) {
        auto array = py::module_::import("numpy")
            .attr("asarray")(value)
            .cast<py::array>();

        const auto kind = array.dtype().kind();

        if (kind != 'b' && kind != 'i' && kind != 'u' && kind != 'f') {
            throw py::type_error("Expected real numeric values.");
        }

        return DoubleArray(array);
    }

    std::vector<double> read_vector(py::handle value) {
        const auto array = numeric_array(value);

        if (array.ndim() != 1) {
            throw py::value_error("Expected a one-dimensional array.");
        }

        std::vector<double> result(
            static_cast<std::size_t>(array.size())
        );

        std::copy_n(array.data(), array.size(), result.begin());

        return result;
    }

    template<typename T>
    py::array_t<T> copy_array(std::span<const T> values) {
        py::array_t<T> result(
            static_cast<py::ssize_t>(values.size())
        );

        std::copy(
            values.begin(),
            values.end(),
            result.mutable_data()
        );

        return result;
    }

    template<typename T>
    py::array_t<T> copy_array(const std::vector<T>& values) {
        return copy_array(std::span<const T>(values));
    }

    template<typename T>
    py::array_t<T> copy_matrix(
        const std::vector<T>& values,
        std::size_t rows,
        std::size_t columns
    ) {
        py::array_t<T> result(
            py::array::ShapeContainer{
                static_cast<py::ssize_t>(rows),
                static_cast<py::ssize_t>(columns)
            }
        );

        std::copy(
            values.begin(),
            values.end(),
            result.mutable_data()
        );

        return result;
    }

    template<typename Owner, typename T>
    auto array_member(std::vector<T> Owner::* member) {
        return [member](const Owner& object) {
            return copy_array(object.*member);
            };
    }

    template<typename Owner, typename T>
    auto array_member(
        std::optional<std::vector<T>> Owner::* member
    ) {
        return [member](const Owner& object) -> py::object {
            const auto& value = object.*member;

            if (!value) {
                return py::none();
            }

            return copy_array(*value);
            };
    }

    template<typename Owner>
    void bind_vector_property(
        py::class_<Owner>& type,
        const char* name,
        std::vector<double> Owner::* member
    ) {
        type.def_property(
            name,
            array_member(member),
            [member](Owner& object, py::handle value) {
                object.*member = read_vector(value);
            }
        );
    }

    void copy_output(
        py::handle value,
        std::span<double> output
    ) {
        const auto array = numeric_array(value);

        if (array.ndim() != 1 ||
            static_cast<std::size_t>(array.size()) != output.size()) {
            throw py::value_error(
                "Model output dimensions must match target dimensions."
            );
        }

        std::copy_n(array.data(), array.size(), output.begin());
    }

    void copy_jacobian(
        py::handle value,
        std::span<double> output,
        std::size_t rows,
        std::size_t columns
    ) {
        const auto array = numeric_array(value);

        if (array.ndim() != 2 ||
            static_cast<std::size_t>(array.shape(0)) != rows ||
            static_cast<std::size_t>(array.shape(1)) != columns) {
            throw py::value_error(
                "Jacobian dimensions must match model and parameter dimensions."
            );
        }

        std::copy_n(array.data(), array.size(), output.begin());
    }

    struct PythonCallback {
        std::vector<std::size_t> parameter_sizes;

        py::function model;
        py::object jacobian;

        bool direct = false;

        bool operator()(
            const double* const* parameters,
            std::span<double> output,
            std::span<const std::span<double>> jacobians = {}
            ) const {
            py::gil_scoped_acquire acquire;

            py::tuple arguments(parameter_sizes.size());

            for (std::size_t i = 0; i < parameter_sizes.size(); ++i) {
                auto argument = copy_array(
                    std::span<const double>(
                        parameters[i],
                        parameter_sizes[i]
                    )
                );

                argument.attr("setflags")(py::arg("write") = false);
                arguments[i] = std::move(argument);
            }

            copy_output(model(*arguments), output);

            if (jacobians.empty()) {
                return true;
            }

            const auto derivatives = jacobian(*arguments);

            if (direct) {
                if (!jacobians.front().empty()) {
                    copy_jacobian(
                        derivatives,
                        jacobians.front(),
                        output.size(),
                        parameter_sizes.front()
                    );
                }
            }
            else {
                if (!py::isinstance<py::sequence>(derivatives)) {
                    throw py::type_error(
                        "Expected a sequence of Jacobian matrices."
                    );
                }

                const auto matrices =
                    py::reinterpret_borrow<py::sequence>(derivatives);

                if (matrices.size() != parameter_sizes.size()) {
                    throw py::value_error(
                        "Expected one Jacobian matrix per parameter block."
                    );
                }

                for (std::size_t i = 0; i < jacobians.size(); ++i) {
                    if (jacobians[i].empty()) {
                        continue;
                    }

                    copy_jacobian(
                        matrices[i],
                        jacobians[i],
                        output.size(),
                        parameter_sizes[i]
                    );
                }
            }

            return true;
        }
    };

    enum class Registration {
        Model,
        Regularization,
        Equality,
        Inequality
    };

    class PythonProblem {
    public:
        ParameterId add_parameters(Parameters parameters) {
            parameter_sizes_.push_back(parameters.initial.size());

            try {
                return problem_.add_parameters(std::move(parameters));
            }
            catch (...) {
                parameter_sizes_.pop_back();
                throw;
            }
        }

        void add(
            Registration registration,
            std::vector<ParameterId> parameters,
            std::vector<double> values,
            py::function model,
            py::object jacobian,
            ModelOptions options = {},
            bool direct = false
        ) {
            std::vector<std::size_t> sizes;
            sizes.reserve(parameters.size());

            for (const auto id : parameters) {
                if (id >= parameter_sizes_.size()) {
                    throw std::invalid_argument(
                        "Model references an invalid parameter block."
                    );
                }

                sizes.push_back(parameter_sizes_[id]);
            }

            if (!jacobian.is_none() && !PyCallable_Check(jacobian.ptr())) {
                throw py::type_error("Jacobian must be callable or None.");
            }

            const bool analytical = !jacobian.is_none();

            PythonCallback callback{
                std::move(sizes),
                std::move(model),
                std::move(jacobian),
                direct
            };

            if (analytical) {
                register_callback<Diff::Analytical>(
                    registration,
                    std::move(parameters),
                    std::move(values),
                    std::move(callback),
                    std::move(options)
                );
            }
            else {
                register_callback<Diff::Numeric>(
                    registration,
                    std::move(parameters),
                    std::move(values),
                    std::move(callback),
                    std::move(options)
                );
            }
        }

        const Problem& native() const {
            return problem_;
        }

    private:
        Problem problem_;
        std::vector<std::size_t> parameter_sizes_;

        template<Diff Method>
        void register_callback(
            Registration registration,
            std::vector<ParameterId> parameters,
            std::vector<double> values,
            PythonCallback callback,
            ModelOptions options
        ) {
            switch (registration) {
            case Registration::Model:
                problem_.add_model<Method>(
                    std::move(parameters),
                    std::move(values),
                    std::move(callback),
                    std::move(options)
                );
                break;

            case Registration::Regularization:
                problem_.add_regularization<Method>(
                    std::move(parameters),
                    std::move(values),
                    std::move(callback),
                    std::move(options)
                );
                break;

            case Registration::Equality:
                problem_.add_equality_constraint<Method>(
                    std::move(parameters),
                    std::move(values),
                    std::move(callback)
                );
                break;

            case Registration::Inequality:
                problem_.add_inequality_constraint<Method>(
                    std::move(parameters),
                    std::move(values),
                    std::move(callback)
                );
                break;
            }
        }
    };

    Result solve_native(Problem problem, SolverOptions options) {
        py::gil_scoped_release release;

        return invergent::solve(problem, options);
    }

    void bind_enums(py::module_& m) {
        py::enum_<Backend>(m, "Backend")
            .value("CPU", Backend::CPU)
            .value("CUDA", Backend::CUDA);

        py::enum_<LinearSolver>(m, "LinearSolver")
            .value("DenseQR", LinearSolver::DenseQR)
            .value(
                "SparseNormalCholesky",
                LinearSolver::SparseNormalCholesky
            );

        py::enum_<Loss>(m, "Loss")
            .value("Huber", Loss::Huber)
            .value("SoftL1", Loss::SoftL1)
            .value("Cauchy", Loss::Cauchy)
            .value("Tukey", Loss::Tukey);

        py::enum_<RankMethod>(m, "RankMethod")
            .value("DenseSVD", RankMethod::DenseSVD)
            .value("SparseQR", RankMethod::SparseQR);

        py::enum_<nlopt::algorithm> algorithms(m, "NloptAlgorithm");

        for (int i = 0; i < NLOPT_NUM_ALGORITHMS; ++i) {
            const auto algorithm = static_cast<nlopt_algorithm>(i);

            auto name = std::string_view(
                nlopt_algorithm_to_string(algorithm)
            );

            if (name.starts_with("NLOPT_")) {
                name.remove_prefix(6);
            }

            algorithms.value(
                std::string(name).c_str(),
                static_cast<nlopt::algorithm>(i)
            );
        }
    }

    void bind_options(py::module_& m) {
        py::class_<Parameters> parameters(m, "Parameters");

        parameters
            .def(
                py::init([](
                    py::handle initial,
                    py::handle lower,
                    py::handle upper,
                    std::vector<std::size_t> fixed_indices
                    ) {
                        return Parameters{
                            read_vector(initial),
                            read_vector(lower),
                            read_vector(upper),
                            std::move(fixed_indices)
                        };
                    }),
                py::arg("initial"),
                py::arg("lower") = py::tuple(),
                py::arg("upper") = py::tuple(),
                py::arg("fixed_indices") = std::vector<std::size_t>{}
            )
            .def_property(
                "fixed_indices",
                array_member(&Parameters::fixed_indices),
                [](Parameters& p, std::vector<std::size_t> indices) {
                    p.fixed_indices = std::move(indices);
                }
            );

        bind_vector_property(parameters, "initial", &Parameters::initial);
        bind_vector_property(parameters, "lower", &Parameters::lower);
        bind_vector_property(parameters, "upper", &Parameters::upper);

        py::class_<RobustLoss>(m, "RobustLoss")
            .def(
                py::init([](Loss type, double scale) {
                    return RobustLoss{ type, scale };
                    }),
                py::arg("type"),
                py::arg("scale")
            )
            .def_readwrite("type", &RobustLoss::type)
            .def_readwrite("scale", &RobustLoss::scale);

        py::class_<ModelOptions> model_options(m, "ModelOptions");

        model_options
            .def(
                py::init([](
                    py::handle weights,
                    std::optional<RobustLoss> loss
                    ) {
                        return ModelOptions{
                            read_vector(weights),
                            std::move(loss)
                        };
                    }),
                py::arg("weights") = py::tuple(),
                py::arg("loss") = std::nullopt
            )
            .def_readwrite("loss", &ModelOptions::loss);

        bind_vector_property(
            model_options,
            "weights",
            &ModelOptions::weights
        );

        py::class_<UncertaintyOptions>(m, "UncertaintyOptions")
            .def(
                py::init([](std::optional<double> noise_variance) {
                    return UncertaintyOptions{ noise_variance };
                    }),
                py::arg("noise_variance") = std::nullopt
            )
            .def_readwrite(
                "noise_variance",
                &UncertaintyOptions::noise_variance
            );

        py::class_<AnalysisOptions>(m, "AnalysisOptions")
            .def(py::init<>())
            .def_readwrite("rank_method", &AnalysisOptions::rank_method)
            .def_readwrite(
                "relative_rank_threshold",
                &AnalysisOptions::relative_rank_threshold
            )
            .def_readwrite(
                "sparse_pivot_threshold",
                &AnalysisOptions::sparse_pivot_threshold
            )
            .def_readwrite(
                "compute_null_space",
                &AnalysisOptions::compute_null_space
            )
            .def_readwrite("uncertainty", &AnalysisOptions::uncertainty);

        py::class_<NloptOptions>(m, "NloptOptions")
            .def(
                py::init<nlopt::algorithm>(),
                py::arg("algorithm")
            )
            .def_readwrite("algorithm", &NloptOptions::algorithm)
            .def_readwrite("max_evaluations", &NloptOptions::max_evaluations)
            .def_readwrite("max_time", &NloptOptions::max_time)
            .def_readwrite("stop_value", &NloptOptions::stop_value)
            .def_readwrite("ftol_rel", &NloptOptions::ftol_rel)
            .def_readwrite("ftol_abs", &NloptOptions::ftol_abs)
            .def_readwrite("xtol_rel", &NloptOptions::xtol_rel)
            .def_readwrite("xtol_abs", &NloptOptions::xtol_abs)
            .def_readwrite("population", &NloptOptions::population)
            .def_readwrite("local_algorithm", &NloptOptions::local_algorithm);

        py::class_<SolverOptions> solver_options(m, "SolverOptions");

        solver_options
            .def(py::init<>())
            .def_readwrite("backend", &SolverOptions::backend)
            .def_readwrite("linear_solver", &SolverOptions::linear_solver)
            .def_readwrite("max_iterations", &SolverOptions::max_iterations)
            .def_readwrite("num_threads", &SolverOptions::num_threads)
            .def_readwrite(
                "function_tolerance",
                &SolverOptions::function_tolerance
            )
            .def_readwrite(
                "parameter_tolerance",
                &SolverOptions::parameter_tolerance
            )
            .def_readwrite(
                "gradient_tolerance",
                &SolverOptions::gradient_tolerance
            )
            .def_readwrite("nlopt", &SolverOptions::nlopt)
            .def_readwrite("analysis", &SolverOptions::analysis);

        bind_vector_property(
            solver_options,
            "target_tolerances",
            &SolverOptions::target_tolerances
        );
    }

    void bind_results(py::module_& m) {
        py::class_<CudaStatus>(m, "CudaStatus")
            .def_readonly("build_enabled", &CudaStatus::build_enabled)
            .def_readonly("device_count", &CudaStatus::device_count)
            .def_readonly("error", &CudaStatus::error)
            .def("available", &CudaStatus::available);

        py::class_<SparseJacobian>(m, "SparseJacobian")
            .def_readonly("rows", &SparseJacobian::rows)
            .def_readonly("columns", &SparseJacobian::columns)
            .def_property_readonly(
                "row_offsets",
                array_member(&SparseJacobian::row_offsets)
            )
            .def_property_readonly(
                "column_indices",
                array_member(&SparseJacobian::column_indices)
            )
            .def_property_readonly(
                "values",
                array_member(&SparseJacobian::values)
            );

        py::class_<UncertaintyResult>(m, "UncertaintyResult")
            .def_readonly(
                "noise_variance",
                &UncertaintyResult::noise_variance
            )
            .def_readonly(
                "degrees_of_freedom",
                &UncertaintyResult::degrees_of_freedom
            )
            .def_property_readonly(
                "covariance",
                [](const UncertaintyResult& r) {
                    const auto size = r.variances.size();

                    return copy_matrix(r.covariance, size, size);
                }
            )
            .def_property_readonly(
                "variances",
                array_member(&UncertaintyResult::variances)
            )
            .def_property_readonly(
                "standard_errors",
                array_member(&UncertaintyResult::standard_errors)
            )
            .def_property_readonly(
                "correlation",
                [](const UncertaintyResult& r) -> py::object {
                    if (!r.correlation) {
                        return py::none();
                    }

                    const auto size = r.variances.size();

                    return copy_matrix(*r.correlation, size, size);
                }
            );

        py::class_<AnalysisResult>(m, "AnalysisResult")
            .def_readonly("rank_method", &AnalysisResult::rank_method)
            .def_readonly("rank", &AnalysisResult::rank)
            .def_readonly("nullity", &AnalysisResult::nullity)
            .def_readonly("condition_number", &AnalysisResult::condition_number)
            .def_readonly("raw_jacobian", &AnalysisResult::raw_jacobian)
            .def_readonly("weighted_jacobian", &AnalysisResult::weighted_jacobian)
            .def_readonly("uncertainty", &AnalysisResult::uncertainty)
            .def_readonly("message", &AnalysisResult::message)
            .def_readonly(
                "uncertainty_message",
                &AnalysisResult::uncertainty_message
            )
            .def_property_readonly(
                "free_parameter_indices",
                array_member(&AnalysisResult::free_parameter_indices)
            )
            .def_property_readonly(
                "raw_sensitivity",
                array_member(&AnalysisResult::raw_sensitivity)
            )
            .def_property_readonly(
                "weighted_sensitivity",
                array_member(&AnalysisResult::weighted_sensitivity)
            )
            .def_property_readonly(
                "singular_values",
                array_member(&AnalysisResult::singular_values)
            )
            .def_property_readonly(
                "null_space",
                [](const AnalysisResult& r) -> py::object {
                    if (!r.null_space) {
                        return py::none();
                    }

                    return copy_matrix(
                        *r.null_space,
                        r.free_parameter_indices.size(),
                        r.nullity.value()
                    );
                }
            );

        py::class_<Result>(m, "Result")
            .def_property_readonly(
                "parameters",
                array_member(&Result::parameters)
            )
            .def_property_readonly(
                "parameter_offsets",
                array_member(&Result::parameter_offsets)
            )
            .def_property_readonly(
                "predicted",
                array_member(&Result::predicted)
            )
            .def_property_readonly(
                "residuals",
                array_member(&Result::residuals)
            )
            .def_property_readonly(
                "constraint_values",
                array_member(&Result::constraint_values)
            )
            .def_readonly("final_cost", &Result::final_cost)
            .def_readonly("target_met", &Result::target_met)
            .def_readonly("converged", &Result::converged)
            .def_readonly("solution_usable", &Result::solution_usable)
            .def_readonly("termination", &Result::termination)
            .def_readonly("message", &Result::message)
            .def_readonly("evaluation_message", &Result::evaluation_message)
            .def_readonly("requested_backend", &Result::requested_backend)
            .def_readonly(
                "requested_linear_solver",
                &Result::requested_linear_solver
            )
            .def_readonly("linear_solver_used", &Result::linear_solver_used)
            .def_readonly(
                "linear_algebra_library",
                &Result::linear_algebra_library
            )
            .def_readonly("num_linear_solves", &Result::num_linear_solves)
            .def_readonly("num_iterations", &Result::num_iterations)
            .def_readonly("total_solver_time", &Result::total_solver_time)
            .def_readonly("linear_solver_time", &Result::linear_solver_time)
            .def_readonly(
                "residual_evaluation_time",
                &Result::residual_evaluation_time
            )
            .def_readonly(
                "jacobian_evaluation_time",
                &Result::jacobian_evaluation_time
            )
            .def_readonly(
                "requested_nlopt_algorithm",
                &Result::requested_nlopt_algorithm
            )
            .def_readonly("nlopt_result_code", &Result::nlopt_result_code)
            .def_readonly(
                "num_objective_evaluations",
                &Result::num_objective_evaluations
            )
            .def_readonly("constraints_met", &Result::constraints_met)
            .def_readonly("analysis", &Result::analysis)
            .def_readonly("analysis_message", &Result::analysis_message)
            .def(
                "parameter_block",
                [](const Result& r, ParameterId id) {
                    return copy_array(r.parameter_block(id));
                },
                py::arg("id")
            );
    }

    void bind_problem(py::module_& m) {
        py::class_<PythonProblem>(m, "Problem")
            .def(py::init<>())
            .def(
                "add_parameters",
                &PythonProblem::add_parameters,
                py::arg("parameters")
            )
            .def(
                "add_model",
                [](
                    PythonProblem& problem,
                    std::vector<ParameterId> parameters,
                    py::handle target,
                    py::function model,
                    ModelOptions options,
                    py::object jacobian
                    ) {
                        problem.add(
                            Registration::Model,
                            std::move(parameters),
                            read_vector(target),
                            std::move(model),
                            std::move(jacobian),
                            std::move(options)
                        );
                },
                py::arg("parameters"),
                py::arg("target"),
                py::arg("model"),
                py::arg("options") = ModelOptions{},
                py::arg("jacobian") = py::none()
            )
            .def(
                "add_regularization",
                [](
                    PythonProblem& problem,
                    std::vector<ParameterId> parameters,
                    py::handle reference,
                    py::function model,
                    ModelOptions options,
                    py::object jacobian
                    ) {
                        problem.add(
                            Registration::Regularization,
                            std::move(parameters),
                            read_vector(reference),
                            std::move(model),
                            std::move(jacobian),
                            std::move(options)
                        );
                },
                py::arg("parameters"),
                py::arg("reference"),
                py::arg("model"),
                py::arg("options") = ModelOptions{},
                py::arg("jacobian") = py::none()
            )
            .def(
                "add_equality_constraint",
                [](
                    PythonProblem& problem,
                    std::vector<ParameterId> parameters,
                    py::handle tolerances,
                    py::function model,
                    py::object jacobian
                    ) {
                        problem.add(
                            Registration::Equality,
                            std::move(parameters),
                            read_vector(tolerances),
                            std::move(model),
                            std::move(jacobian)
                        );
                },
                py::arg("parameters"),
                py::arg("tolerances"),
                py::arg("model"),
                py::arg("jacobian") = py::none()
            )
            .def(
                "add_inequality_constraint",
                [](
                    PythonProblem& problem,
                    std::vector<ParameterId> parameters,
                    py::handle tolerances,
                    py::function model,
                    py::object jacobian
                    ) {
                        problem.add(
                            Registration::Inequality,
                            std::move(parameters),
                            read_vector(tolerances),
                            std::move(model),
                            std::move(jacobian)
                        );
                },
                py::arg("parameters"),
                py::arg("tolerances"),
                py::arg("model"),
                py::arg("jacobian") = py::none()
            );

        m.def(
            "solve",
            [](const PythonProblem& problem, SolverOptions options) {
                return solve_native(
                    problem.native(),
                    std::move(options)
                );
            },
            py::arg("problem"),
            py::arg("options") = SolverOptions{}
        );

        m.def(
            "solve",
            [](
                py::function model,
                py::handle target,
                Parameters parameters,
                SolverOptions options,
                ModelOptions model_options,
                py::object jacobian
                ) {
                    PythonProblem problem;

                    const auto id =
                        problem.add_parameters(std::move(parameters));

                    problem.add(
                        Registration::Model,
                        { id },
                        read_vector(target),
                        std::move(model),
                        std::move(jacobian),
                        std::move(model_options),
                        true
                    );

                    return solve_native(
                        problem.native(),
                        std::move(options)
                    );
            },
            py::arg("model"),
            py::arg("target"),
            py::arg("parameters"),
            py::arg("options") = SolverOptions{},
            py::arg("model_options") = ModelOptions{},
            py::arg("jacobian") = py::none()
        );
    }

} // namespace

PYBIND11_MODULE(invergent, m) {
    m.doc() = "Numerical inverse problems and parameter estimation.";

    bind_enums(m);
    bind_options(m);
    bind_results(m);
    bind_problem(m);

    m.def("cuda_status", &invergent::cuda_status);
}