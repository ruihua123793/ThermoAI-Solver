"""Steady thermal solvers and Fourier neural operator models."""

from importlib.metadata import PackageNotFoundError, version

from .backends import BackendUnavailableError, UnsupportedConfigurationError, capabilities
from .solver import HeatProblem, SolverConvergenceError, SolverResult, SolverSession, solve

try:
    __version__ = version("thermoai-solver")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "HeatProblem",
    "SolverResult",
    "SolverSession",
    "SolverConvergenceError",
    "solve",
    "capabilities",
    "BackendUnavailableError",
    "UnsupportedConfigurationError",
]
