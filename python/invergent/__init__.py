import os as _os
from importlib.metadata import distribution as _distribution
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError


_dll_handles = []

try:
    _distribution("invergent-cu13")
except _PackageNotFoundError:
    pass
else:
    try:
        _distribution("invergent")
    except _PackageNotFoundError:
        pass
    else:
        raise ImportError(
            "invergent and invergent-cu13 cannot be installed together. "
            "Uninstall both packages and reinstall only one."
        )

    if _os.name == "nt":
        _packages = (
            "nvidia-cublas",
            "nvidia-cusolver",
            "nvidia-cusparse",
            "nvidia-cuda-nvrtc",
            "nvidia-cudss-cu13",
        )

        _dll_directories = set()

        for _package in _packages:
            _dist = _distribution(_package)

            for _file in _dist.files:
                if _file.suffix.lower() == ".dll":
                    _dll_directories.add(_dist.locate_file(_file).parent)

        for _directory in sorted(_dll_directories):
            _dll_handles.append(_os.add_dll_directory(str(_directory)))


# delvewheel: patch

from .invergent import (
    AnalysisOptions,
    AnalysisResult,
    Backend,
    CudaStatus,
    LinearSolver,
    Loss,
    ModelOptions,
    NloptAlgorithm,
    NloptOptions,
    Parameters,
    Problem,
    RankMethod,
    Result,
    RobustLoss,
    SolverOptions,
    SparseJacobian,
    UncertaintyOptions,
    UncertaintyResult,
    cuda_status,
    solve,
)

__all__ = [
    "AnalysisOptions",
    "AnalysisResult",
    "Backend",
    "CudaStatus",
    "LinearSolver",
    "Loss",
    "ModelOptions",
    "NloptAlgorithm",
    "NloptOptions",
    "Parameters",
    "Problem",
    "RankMethod",
    "Result",
    "RobustLoss",
    "SolverOptions",
    "SparseJacobian",
    "UncertaintyOptions",
    "UncertaintyResult",
    "cuda_status",
    "solve",
]