"""Backend selection and capability contracts for numerical solvers."""

from __future__ import annotations

import importlib
import importlib.util
from functools import lru_cache

from ._validation import boolean


class BackendUnavailableError(RuntimeError):
    """The requested execution backend is not installed or usable."""


class UnsupportedConfigurationError(ValueError):
    """A backend cannot execute the requested algorithm or boundary type."""


@lru_cache(maxsize=1)
def load_native():
    for name in ("thermoai._thermoai", "_thermoai"):
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise BackendUnavailableError(
                    f"Native extension dependency is missing: {exc}"
                ) from exc
        except ImportError as exc:
            raise BackendUnavailableError(
                f"The native extension could not be loaded: {exc}"
            ) from exc
    raise BackendUnavailableError(
        "Install thermoai-solver with its native extension, or build it with CMake"
    )


def capabilities(*, check_runtime: bool = False) -> dict:
    """Describe supported combinations; None availability means not probed.

    check_runtime=True also compiles the packaged NVRTC kernels, cached for
    subsequent solves. The default query does not load CuPy or initialize CUDA.
    """
    check_runtime = boolean(check_runtime, name="check_runtime")
    native = None
    native_error = None
    try:
        native = load_native()
    except BackendUnavailableError as exc:
        native_error = str(exc)
    cupy_installed = importlib.util.find_spec("cupy") is not None
    native_cuda = bool(native is not None and getattr(native, "native_cuda_available", False))
    result = {
        "cpu": {
            "methods": ["cg", "jacobi"],
            "kernels": [],
            "boundary_types": ["dirichlet", "neumann"],
            "supports_sessions": True,
            "available": native is not None,
            "reason": native_error,
        },
        "cuda_nvrtc": {
            "methods": ["jacobi"],
            "kernels": ["global", "shared"],
            "boundary_types": ["dirichlet"],
            "supports_sessions": True,
            "available": None if cupy_installed else False,
            "reason": None if cupy_installed else "CuPy is not installed",
        },
        "cuda_native": {
            "methods": ["jacobi"],
            "kernels": ["global", "shared"],
            "boundary_types": ["dirichlet"],
            "supports_sessions": False,
            "available": None if native_cuda else False,
            "reason": None if native_cuda else "Native CUDA was not built",
        },
    }
    if check_runtime:
        if cupy_installed:
            try:
                from .gpu import _kernels, gpu_environment

                result["cuda_nvrtc"]["environment"] = gpu_environment()
                _kernels()
                result["cuda_nvrtc"]["available"] = True
            except (BackendUnavailableError, OSError, RuntimeError) as exc:
                result["cuda_nvrtc"].update(available=False, reason=str(exc))
        if native_cuda:
            try:
                count = native.cuda_device_count()
                result["cuda_native"].update(
                    available=count > 0, reason=None if count else "No CUDA device is visible"
                )
            except RuntimeError as exc:
                result["cuda_native"].update(available=False, reason=str(exc))
    return result


def select_backend(solver=None, *, method=None, backend=None, kernel=None):
    """Resolve legacy solver aliases into independent execution choices."""
    for name, value in (
        ("solver", solver),
        ("method", method),
        ("backend", backend),
        ("kernel", kernel),
    ):
        if value is not None and not isinstance(value, str):
            raise UnsupportedConfigurationError(f"{name} must be a string")
    if solver is not None:
        if method is not None:
            raise ValueError("Specify method or the legacy solver argument, not both")
        aliases = {
            "cg": ("cg", "cpu", None),
            "jacobi": ("jacobi", "cpu", None),
            "cuda_naive": ("jacobi", "cuda_nvrtc", "global"),
            "cuda_shared": ("jacobi", "cuda_nvrtc", "shared"),
        }
        if not isinstance(solver, str) or solver not in aliases:
            raise UnsupportedConfigurationError(f"Unknown solver: {solver}")
        method, legacy_backend, legacy_kernel = aliases[solver]
        if backend is not None and backend not in (
            legacy_backend,
            "cuda" if legacy_backend == "cuda_nvrtc" else legacy_backend,
        ):
            raise ValueError("Legacy solver and backend disagree; use method/backend explicitly")
        backend = legacy_backend
        if kernel is not None and kernel != legacy_kernel:
            raise ValueError("Legacy solver and kernel disagree")
        kernel = legacy_kernel
    method = "cg" if method is None else method
    backend = "cpu" if backend is None else backend
    backend = "cuda_nvrtc" if backend == "cuda" else backend
    if backend not in ("cpu", "cuda_nvrtc", "cuda_native"):
        raise UnsupportedConfigurationError(f"Unknown backend: {backend}")
    if backend == "cpu":
        if method not in ("cg", "jacobi") or kernel is not None:
            raise UnsupportedConfigurationError(
                "CPU supports cg/jacobi without a CUDA kernel selection"
            )
    else:
        kernel = "shared" if kernel is None else kernel
        if method != "jacobi" or kernel not in ("global", "shared"):
            raise UnsupportedConfigurationError(
                "CUDA supports method='jacobi', kernel='global' or 'shared'"
            )
    return method, backend, kernel
