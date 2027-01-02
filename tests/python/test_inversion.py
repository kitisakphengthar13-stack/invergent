import gc
import os
import traceback
import weakref

import numpy as np
import pytest

from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import least_squares, minimize
from scipy.sparse import csr_matrix

# Native runtime library discovery for development builds.
dll_handles = []

if os.name == "nt":
    for directory in os.environ.get("INVERGENT_TEST_DLL_DIRS", "").split(os.pathsep):
        if directory:
            dll_handles.append(os.add_dll_directory(directory))

import invergent as inv


LINEAR_SOLVERS = [
    inv.LinearSolver.DenseQR,
    inv.LinearSolver.SparseNormalCholesky,
]

RANK_METHODS = [
    inv.RankMethod.DenseSVD,
    inv.RankMethod.SparseQR,
]


def solver_options():
    options = inv.SolverOptions()
    options.function_tolerance = 1e-12
    options.parameter_tolerance = 1e-12
    options.gradient_tolerance = 1e-12
    return options


def dense_jacobian(jacobian):
    return csr_matrix(
        (
            jacobian.values,
            jacobian.column_indices,
            jacobian.row_offsets,
        ),
        shape=(jacobian.rows, jacobian.columns),
    ).toarray()


def assert_usable(result):
    assert result.solution_usable, result.message


def test_default_options():
    options = inv.SolverOptions()

    assert options.backend == inv.Backend.CPU
    assert options.linear_solver == inv.LinearSolver.DenseQR
    assert options.max_iterations is None
    assert options.num_threads is None
    assert options.nlopt is None
    assert options.analysis is None


@pytest.mark.parametrize("linear_solver", LINEAR_SOLVERS)
@pytest.mark.parametrize("analytical", [False, True])
def test_direct_nonlinear(linear_solver, analytical):
    options = solver_options()
    options.linear_solver = linear_solver
    options.target_tolerances = [1e-8]

    def model(x):
        return [x[0] ** 2]

    def jacobian(x):
        return [[2.0 * x[0]]]

    result = inv.solve(
        model=model,
        target=[25.0],
        parameters=inv.Parameters(initial=[2.0]),
        options=options,
        jacobian=jacobian if analytical else None,
    )

    assert_usable(result)
    assert result.converged
    assert result.target_met is True
    assert_allclose(result.parameters, [5.0], atol=1e-8)
    assert_allclose(result.predicted, [25.0], atol=1e-8)
    assert_allclose(result.residuals, [0.0], atol=1e-8)
    assert result.final_cost == pytest.approx(0.0, abs=1e-14)
    assert result.analysis is None


@pytest.mark.parametrize("analytical", [False, True])
def test_nonlinear_against_scipy(analytical):
    time = np.linspace(0.0, 3.0, 24)

    target = (
        2.5 * np.exp(-0.8 * time)
        + 0.3
        + 0.025 * np.sin(5.0 * time)
    )

    initial = np.array([1.8, 0.5, 0.1])
    lower = np.array([0.0, 0.0, -1.0])
    upper = np.array([5.0, 3.0, 2.0])

    weights = np.linspace(1.0, 2.0, time.size)

    def model(x):
        a, b, c = x
        return a * np.exp(-b * time) + c

    def jacobian(x):
        a, b, _ = x
        exponential = np.exp(-b * time)

        return np.column_stack((
            exponential,
            -a * time * exponential,
            np.ones_like(time),
        ))

    reference = least_squares(
        lambda x: np.sqrt(weights) * (model(x) - target),
        initial,
        jac=lambda x: np.sqrt(weights)[:, None] * jacobian(x),
        bounds=(lower, upper),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )

    result = inv.solve(
        model=model,
        target=target,
        parameters=inv.Parameters(
            initial=initial,
            lower=lower,
            upper=upper,
        ),
        options=solver_options(),
        model_options=inv.ModelOptions(weights=weights),
        jacobian=jacobian if analytical else None,
    )

    assert reference.success, reference.message
    assert_usable(result)

    assert_allclose(
        result.parameters,
        reference.x,
        rtol=1e-6,
        atol=1e-8,
    )

    assert_allclose(
        result.predicted,
        model(reference.x),
        rtol=1e-6,
        atol=1e-8,
    )

    assert_allclose(
        result.residuals,
        result.predicted - target,
        atol=1e-12,
    )

    assert result.final_cost == pytest.approx(
        reference.cost,
        rel=1e-7,
        abs=1e-10,
    )


@pytest.mark.parametrize("analytical", [False, True])
def test_structured_multiple_solutions(analytical):
    problem = inv.Problem()

    a = problem.add_parameters(inv.Parameters(initial=[1.0]))
    b = problem.add_parameters(inv.Parameters(initial=[4.0]))

    def model(x, y):
        return [
            x[0] + y[0],
            x[0] * y[0],
        ]

    def jacobian(x, y):
        return [
            [[1.0], [y[0]]],
            [[1.0], [x[0]]],
        ]

    problem.add_model(
        parameters=[a, b],
        target=[5.0, 6.0],
        model=model,
        jacobian=jacobian if analytical else None,
    )

    result = inv.solve(problem, solver_options())

    assert_usable(result)

    assert_allclose(
        np.sort(result.parameters),
        [2.0, 3.0],
        atol=1e-8,
    )

    assert_allclose(result.predicted, [5.0, 6.0], atol=1e-8)
    assert_array_equal(result.parameter_offsets, [0, 1, 2])


def test_shared_parameter_blocks():
    problem = inv.Problem()

    a = problem.add_parameters(inv.Parameters(initial=[1.0]))
    b = problem.add_parameters(inv.Parameters(initial=[1.0]))

    problem.add_model(
        parameters=[a],
        target=[2.0],
        model=lambda x: x,
    )

    problem.add_model(
        parameters=[a, b],
        target=[5.0],
        model=lambda x, y: [x[0] + y[0]],
    )

    result = inv.solve(problem, solver_options())

    assert_usable(result)

    assert_allclose(result.parameters, [2.0, 3.0], atol=1e-8)
    assert_allclose(result.parameter_block(a), [2.0], atol=1e-8)
    assert_allclose(result.parameter_block(b), [3.0], atol=1e-8)
    assert_allclose(result.predicted, [2.0, 5.0], atol=1e-8)


def test_bounds_and_fixed_parameters():
    initial = np.array([0.5, 3.0])

    result = inv.solve(
        model=lambda x: x,
        target=[2.0, 10.0],
        parameters=inv.Parameters(
            initial=initial,
            lower=[0.0, 0.0],
            upper=[1.0, 20.0],
            fixed_indices=[1],
        ),
        options=solver_options(),
    )

    assert_usable(result)

    assert_allclose(result.parameters, [1.0, 3.0], atol=1e-8)
    assert_array_equal(initial, [0.5, 3.0])


def test_all_parameters_fixed():
    options = solver_options()
    options.target_tolerances = [1e-8]

    result = inv.solve(
        model=lambda x: x,
        target=[5.0],
        parameters=inv.Parameters(
            initial=[2.0],
            fixed_indices=[0],
        ),
        options=options,
    )

    assert_allclose(result.parameters, [2.0])
    assert_allclose(result.predicted, [2.0])
    assert_allclose(result.residuals, [-3.0])
    assert result.final_cost == pytest.approx(4.5)
    assert result.target_met is False


def test_weighted_regularization():
    problem = inv.Problem()
    parameter = problem.add_parameters(inv.Parameters(initial=[1.0]))

    problem.add_model(
        parameters=[parameter],
        target=[4.0],
        model=lambda x: x,
        options=inv.ModelOptions(weights=[2.0]),
    )

    problem.add_regularization(
        parameters=[parameter],
        reference=[2.0],
        model=lambda x: x,
    )

    result = inv.solve(problem, solver_options())

    assert_usable(result)

    assert_allclose(result.parameters, [10.0 / 3.0], atol=1e-8)
    assert_allclose(result.predicted, [10.0 / 3.0], atol=1e-8)
    assert_allclose(result.residuals, [-2.0 / 3.0], atol=1e-8)
    assert result.final_cost == pytest.approx(4.0 / 3.0)


def test_zero_weight():
    result = inv.solve(
        model=lambda x: [x[0], x[0]],
        target=[3.0, 100.0],
        parameters=inv.Parameters(initial=[1.0]),
        model_options=inv.ModelOptions(weights=[1.0, 0.0]),
        options=solver_options(),
    )

    assert_usable(result)

    assert_allclose(result.parameters, [3.0], atol=1e-8)
    assert_allclose(result.predicted, [3.0, 3.0], atol=1e-8)
    assert_allclose(result.residuals, [0.0, -97.0], atol=1e-8)


def test_huber_against_scipy():
    target = np.array([0.0, 0.0, 10.0])

    problem = inv.Problem()
    parameter = problem.add_parameters(inv.Parameters(initial=[2.0]))

    for value in target:
        problem.add_model(
            parameters=[parameter],
            target=[value],
            model=lambda x: x,
            options=inv.ModelOptions(
                loss=inv.RobustLoss(inv.Loss.Huber, 1.0),
            ),
        )

    reference = least_squares(
        lambda x: x[0] - target,
        [2.0],
        loss="huber",
        f_scale=1.0,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )

    result = inv.solve(problem, solver_options())

    assert reference.success
    assert_usable(result)

    assert_allclose(result.parameters, reference.x, atol=1e-6)
    assert_allclose(result.parameters, [0.5], atol=1e-6)
    assert result.final_cost == pytest.approx(reference.cost, abs=1e-8)


def test_nlopt_derivative_free():
    options = inv.SolverOptions()

    nlopt = inv.NloptOptions(inv.NloptAlgorithm.LN_NELDERMEAD)
    nlopt.max_evaluations = 1000
    nlopt.xtol_abs = 1e-10

    options.nlopt = nlopt

    result = inv.solve(
        model=lambda x: [x[0] ** 2],
        target=[25.0],
        parameters=inv.Parameters(
            initial=[2.0],
            lower=[0.0],
            upper=[10.0],
        ),
        options=options,
    )

    assert_usable(result)
    assert_allclose(result.parameters, [5.0], atol=1e-6)

    assert result.requested_nlopt_algorithm is not None
    assert result.nlopt_result_code is not None
    assert result.num_objective_evaluations > 0
    assert result.linear_solver_used is None


@pytest.mark.parametrize("analytical", [False, True])
def test_nonlinear_constraints_against_scipy(analytical):
    problem = inv.Problem()

    parameter = problem.add_parameters(
        inv.Parameters(
            initial=[0.5, 3.5],
            lower=[0.0, 0.0],
            upper=[5.0, 5.0],
        )
    )

    problem.add_model(
        parameters=[parameter],
        target=[3.0, 3.0],
        model=lambda x: x,
        jacobian=(
            lambda x: [np.eye(2)]
        ) if analytical else None,
    )

    problem.add_equality_constraint(
        parameters=[parameter],
        tolerances=[1e-8],
        model=lambda x: [x[0] + x[1] - 4.0],
        jacobian=(
            lambda x: [[[1.0, 1.0]]]
        ) if analytical else None,
    )

    problem.add_inequality_constraint(
        parameters=[parameter],
        tolerances=[1e-8],
        model=lambda x: [x[0] - 1.0],
        jacobian=(
            lambda x: [[[1.0, 0.0]]]
        ) if analytical else None,
    )

    options = inv.SolverOptions()

    nlopt = inv.NloptOptions(inv.NloptAlgorithm.LD_SLSQP)
    nlopt.max_evaluations = 1000
    nlopt.xtol_abs = 1e-10
    nlopt.ftol_abs = 1e-12

    options.nlopt = nlopt

    reference = minimize(
        lambda x: 0.5 * np.sum((x - 3.0) ** 2),
        [0.5, 3.5],
        method="SLSQP",
        bounds=[(0.0, 5.0), (0.0, 5.0)],
        constraints=[
            {
                "type": "eq",
                "fun": lambda x: x[0] + x[1] - 4.0,
            },
            {
                "type": "ineq",
                "fun": lambda x: 1.0 - x[0],
            },
        ],
        options={"ftol": 1e-12},
    )

    result = inv.solve(problem, options)

    assert reference.success, reference.message
    assert_usable(result)
    assert result.constraints_met is True

    assert_allclose(result.parameters, reference.x, atol=1e-6)
    assert_allclose(result.parameters, [1.0, 3.0], atol=1e-6)
    assert_allclose(result.constraint_values, [0.0, 0.0], atol=1e-8)
    assert result.final_cost == pytest.approx(reference.fun, abs=1e-6)


@pytest.mark.parametrize("rank_method", RANK_METHODS)
@pytest.mark.parametrize("analytical", [False, True])
def test_nonlinear_analysis(rank_method, analytical):
    options = solver_options()

    analysis = inv.AnalysisOptions()
    analysis.rank_method = rank_method
    analysis.uncertainty = inv.UncertaintyOptions(noise_variance=2.0)

    options.analysis = analysis

    def model(x):
        a, b = x

        return [
            a * a + b,
            b,
            a * a - b,
        ]

    def jacobian(x):
        return [
            [2.0 * x[0], 1.0],
            [0.0, 1.0],
            [2.0 * x[0], -1.0],
        ]

    weights = np.array([1.0, 2.0, 3.0])

    result = inv.solve(
        model=model,
        target=[7.0, 3.0, 1.0],
        parameters=inv.Parameters(initial=[1.0, 1.0]),
        options=options,
        model_options=inv.ModelOptions(weights=weights),
        jacobian=jacobian if analytical else None,
    )

    assert_usable(result)
    assert result.converged

    assert_allclose(result.parameters, [2.0, 3.0], atol=1e-8)

    analysis = result.analysis

    assert analysis is not None, result.analysis_message
    assert analysis.rank == 2
    assert analysis.nullity == 0

    raw = np.array([
        [4.0, 1.0],
        [0.0, 1.0],
        [4.0, -1.0],
    ])

    weighted = np.sqrt(weights)[:, None] * raw

    assert_array_equal(analysis.free_parameter_indices, [0, 1])

    assert_allclose(
        dense_jacobian(analysis.raw_jacobian),
        raw,
        atol=1e-7,
    )

    assert_allclose(
        dense_jacobian(analysis.weighted_jacobian),
        weighted,
        atol=1e-7,
    )

    assert_allclose(
        analysis.raw_sensitivity,
        np.linalg.norm(raw, axis=0),
        atol=1e-7,
    )

    assert_allclose(
        analysis.weighted_sensitivity,
        np.linalg.norm(weighted, axis=0),
        atol=1e-7,
    )

    uncertainty = analysis.uncertainty

    assert uncertainty is not None, analysis.uncertainty_message

    covariance = 2.0 * np.linalg.inv(weighted.T @ weighted)
    variances = np.diag(covariance)
    standard_errors = np.sqrt(variances)

    correlation = covariance / np.outer(
        standard_errors,
        standard_errors,
    )

    assert uncertainty.noise_variance == pytest.approx(2.0)
    assert uncertainty.degrees_of_freedom == 1

    assert_allclose(uncertainty.covariance, covariance, atol=1e-7)
    assert_allclose(uncertainty.variances, variances, atol=1e-7)
    assert_allclose(uncertainty.standard_errors, standard_errors, atol=1e-7)
    assert_allclose(uncertainty.correlation, correlation, atol=1e-7)


@pytest.mark.parametrize("rank_method", RANK_METHODS)
def test_rank_deficiency(rank_method):
    options = solver_options()

    analysis_options = inv.AnalysisOptions()
    analysis_options.rank_method = rank_method
    analysis_options.compute_null_space = rank_method == inv.RankMethod.DenseSVD
    analysis_options.uncertainty = inv.UncertaintyOptions(noise_variance=1.0)

    options.analysis = analysis_options

    result = inv.solve(
        model=lambda x: [
            x[0] + x[1],
            2.0 * (x[0] + x[1]),
        ],
        target=[3.0, 6.0],
        parameters=inv.Parameters(initial=[0.0, 0.0]),
        options=options,
    )

    assert_usable(result)

    analysis = result.analysis

    assert analysis is not None
    assert analysis.rank == 1
    assert analysis.nullity == 1
    assert analysis.uncertainty is None

    if rank_method == inv.RankMethod.DenseSVD:
        jacobian = dense_jacobian(analysis.weighted_jacobian)
        null_space = analysis.null_space

        assert null_space.shape == (2, 1)

        assert_allclose(jacobian @ null_space, np.zeros((2, 1)), atol=1e-8)
        assert_allclose(null_space.T @ null_space, np.eye(1), atol=1e-8)
    else:
        assert analysis.null_space is None
        assert analysis.singular_values is None
        assert analysis.condition_number is None


@pytest.mark.parametrize("rank_method", RANK_METHODS)
def test_estimated_noise_variance(rank_method):
    options = solver_options()

    analysis = inv.AnalysisOptions()
    analysis.rank_method = rank_method
    analysis.uncertainty = inv.UncertaintyOptions()

    options.analysis = analysis

    result = inv.solve(
        model=lambda x: [x[0], x[0], x[0]],
        target=[1.0, 3.0, 100.0],
        parameters=inv.Parameters(initial=[2.0]),
        options=options,
        model_options=inv.ModelOptions(weights=[1.0, 3.0, 0.0]),
    )

    assert_usable(result)

    assert_allclose(result.parameters, [2.5], atol=1e-8)

    uncertainty = result.analysis.uncertainty

    assert uncertainty is not None
    assert uncertainty.degrees_of_freedom == 1
    assert uncertainty.noise_variance == pytest.approx(3.0)
    assert_allclose(uncertainty.covariance, [[0.75]], atol=1e-8)


@pytest.mark.parametrize("target", [
    np.array([[1.0, 2.0]]),
    np.array([[[1.0]]]),
])
def test_invalid_target_dimensions(target):
    with pytest.raises(ValueError):
        inv.solve(
            model=lambda x: x,
            target=target,
            parameters=inv.Parameters(initial=[1.0]),
        )


@pytest.mark.parametrize("output", [
    [],
    [1.0, 2.0],
    [[1.0]],
])
def test_invalid_callback_output(output):
    with pytest.raises(ValueError):
        inv.solve(
            model=lambda x: output,
            target=[1.0],
            parameters=inv.Parameters(initial=[2.0]),
        )


@pytest.mark.parametrize("output", [
    [1.0],
    [[1.0, 2.0]],
    [[[1.0]]],
])
def test_invalid_analytical_jacobian(output):
    with pytest.raises(ValueError):
        inv.solve(
            model=lambda x: x,
            target=[1.0],
            parameters=inv.Parameters(initial=[2.0]),
            jacobian=lambda x: output,
        )


@pytest.mark.parametrize("initial", [
    [],
    [np.nan],
    [np.inf],
])
def test_invalid_initial_parameters(initial):
    with pytest.raises(ValueError):
        inv.solve(
            model=lambda x: x,
            target=[1.0],
            parameters=inv.Parameters(initial=initial),
        )


def test_invalid_parameter_block():
    result = inv.solve(
        model=lambda x: x,
        target=[1.0],
        parameters=inv.Parameters(initial=[2.0]),
    )

    with pytest.raises(IndexError):
        result.parameter_block(1)


def test_non_contiguous_numpy_inputs():
    initial = np.array([1.0, -99.0, 2.0, -99.0])[::2]
    target = np.array([3.0, -99.0, 4.0, -99.0])[::2]

    assert not initial.flags.c_contiguous
    assert not target.flags.c_contiguous

    result = inv.solve(
        model=lambda x: x,
        target=target,
        parameters=inv.Parameters(initial=initial),
        options=solver_options(),
    )

    assert_usable(result)

    assert_allclose(result.parameters, [3.0, 4.0], atol=1e-8)
    assert_array_equal(initial, [1.0, 2.0])
    assert_array_equal(target, [3.0, 4.0])


@pytest.mark.parametrize("analytical", [False, True])
def test_callback_exception_propagation(analytical):
    class ModelError(Exception):
        pass

    def failing_callback(x):
        raise ModelError("Model evaluation failed.")

    with pytest.raises(ModelError, match="Model evaluation failed.") as error:
        inv.solve(
            model=(lambda x: x) if analytical else failing_callback,
            target=[3.0],
            parameters=inv.Parameters(initial=[1.0]),
            jacobian=failing_callback if analytical else None,
        )

    frames = traceback.extract_tb(error.value.__traceback__)

    assert any(frame.name == "failing_callback" for frame in frames)


def test_callback_ownership():
    class Model:
        def __call__(self, x):
            return [x[0] ** 2]

    model = Model()
    reference = weakref.ref(model)

    problem = inv.Problem()
    parameter = problem.add_parameters(inv.Parameters(initial=[2.0]))

    problem.add_model(
        parameters=[parameter],
        target=[25.0],
        model=model,
    )

    del model
    gc.collect()

    assert reference() is not None

    result = inv.solve(problem, solver_options())

    assert_usable(result)
    assert_allclose(result.parameters, [5.0], atol=1e-8)

    del problem
    gc.collect()

    assert reference() is None


def test_callback_array_lifetime():
    saved = []

    def model(x):
        assert not x.flags.writeable

        saved.append(x)

        return [x[0] ** 2]

    result = inv.solve(
        model=model,
        target=[25.0],
        parameters=inv.Parameters(initial=[2.0]),
        options=solver_options(),
    )

    assert_usable(result)
    assert saved

    snapshots = [x.copy() for x in saved]

    del result
    gc.collect()

    for actual, expected in zip(saved, snapshots):
        assert_array_equal(actual, expected)


def test_result_array_lifetime():
    result = inv.solve(
        model=lambda x: x,
        target=[3.0, 4.0],
        parameters=inv.Parameters(initial=[1.0, 2.0]),
        options=solver_options(),
    )

    parameters = result.parameters
    predicted = result.predicted
    residuals = result.residuals
    block = result.parameter_block(0)

    del result
    gc.collect()

    assert_allclose(parameters, [3.0, 4.0], atol=1e-8)
    assert_allclose(predicted, [3.0, 4.0], atol=1e-8)
    assert_allclose(residuals, [0.0, 0.0], atol=1e-8)
    assert_allclose(block, [3.0, 4.0], atol=1e-8)


@pytest.mark.parametrize("num_threads", [1, 4])
def test_multithreaded_callbacks(num_threads):
    problem = inv.Problem()

    expected = np.arange(1.0, 17.0)

    for value in expected:
        parameter = problem.add_parameters(inv.Parameters(initial=[0.5]))

        problem.add_model(
            parameters=[parameter],
            target=[value],
            model=lambda x: x,
        )

    options = solver_options()
    options.num_threads = num_threads

    result = inv.solve(problem, options)

    assert_usable(result)
    assert_allclose(result.parameters, expected, atol=1e-8)


def test_repeated_solve():
    problem = inv.Problem()

    parameter = problem.add_parameters(inv.Parameters(initial=[2.0]))

    problem.add_model(
        parameters=[parameter],
        target=[25.0],
        model=lambda x: [x[0] ** 2],
    )

    first = inv.solve(problem, solver_options())
    second = inv.solve(problem, solver_options())

    assert_usable(first)
    assert_usable(second)

    assert_allclose(first.parameters, second.parameters, atol=1e-10)


def test_cuda_build_configuration():
    expected = os.environ.get("INVERGENT_TEST_BACKEND")
    status = inv.cuda_status()

    if expected == "cpu":
        assert not status.build_enabled
        assert not status.available()

    elif expected == "cuda":
        assert status.build_enabled
        assert status.available(), status.error


def test_cuda_unavailable():
    if inv.cuda_status().build_enabled:
        pytest.skip("Requires a CPU-only build.")

    options = inv.SolverOptions()
    options.backend = inv.Backend.CUDA

    with pytest.raises(ValueError, match="Invergent was built without CUDA support."):
        inv.solve(
            model=lambda x: x,
            target=[3.0],
            parameters=inv.Parameters(initial=[1.0]),
            options=options,
        )


@pytest.mark.parametrize(
    "linear_solver,expected_library",
    [
        (inv.LinearSolver.DenseQR, "CUDA"),
        (inv.LinearSolver.SparseNormalCholesky, "CUDA_SPARSE"),
    ],
)
def test_cuda_numerical_consistency(linear_solver, expected_library):
    status = inv.cuda_status()

    if os.environ.get("INVERGENT_TEST_BACKEND") != "cuda":
        if not status.available():
            pytest.skip("CUDA execution is unavailable.")

    assert status.available(), status.error

    def model(x):
        return [
            x[0] ** 2 + x[1],
            x[0] - x[1],
            x[1] ** 2,
        ]

    def jacobian(x):
        return [
            [2.0 * x[0], 1.0],
            [1.0, -1.0],
            [0.0, 2.0 * x[1]],
        ]

    parameters = inv.Parameters(initial=[1.0, 1.0])

    cpu_options = solver_options()
    cpu_options.linear_solver = linear_solver

    gpu_options = solver_options()
    gpu_options.backend = inv.Backend.CUDA
    gpu_options.linear_solver = linear_solver

    analysis = inv.AnalysisOptions()
    analysis.uncertainty = inv.UncertaintyOptions(noise_variance=1.0)

    cpu_options.analysis = analysis
    gpu_options.analysis = analysis

    cpu = inv.solve(
        model=model,
        target=[7.0, -1.0, 9.0],
        parameters=parameters,
        options=cpu_options,
        jacobian=jacobian,
    )

    gpu = inv.solve(
        model=model,
        target=[7.0, -1.0, 9.0],
        parameters=parameters,
        options=gpu_options,
        jacobian=jacobian,
    )

    assert_usable(cpu)
    assert_usable(gpu)

    assert gpu.requested_backend == inv.Backend.CUDA
    assert gpu.requested_linear_solver == linear_solver
    assert gpu.linear_algebra_library == expected_library
    assert gpu.num_linear_solves > 0

    assert_allclose(cpu.parameters, [2.0, 3.0], atol=1e-7)
    assert_allclose(gpu.parameters, cpu.parameters, atol=1e-7)
    assert_allclose(gpu.predicted, cpu.predicted, atol=1e-7)
    assert_allclose(gpu.residuals, cpu.residuals, atol=1e-7)

    assert_allclose(
        dense_jacobian(gpu.analysis.raw_jacobian),
        dense_jacobian(cpu.analysis.raw_jacobian),
        atol=1e-7,
    )

    assert_allclose(
        gpu.analysis.uncertainty.covariance,
        cpu.analysis.uncertainty.covariance,
        atol=1e-7,
    )