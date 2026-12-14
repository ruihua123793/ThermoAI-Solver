"""Array-oriented Python facade for the C++ solver; no implicit Python fallback."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from ._validation import boolean, real_array, real_scalar, solver_settings
from .backends import (
    BackendUnavailableError,
    UnsupportedConfigurationError,
    load_native,
    select_backend,
)


@dataclass
class HeatProblem:
    nx: int = 33
    ny: int = 33
    lx: float = 1.0
    ly: float = 1.0
    k: float = 1.0
    source: float | np.ndarray = 0.0
    boundary: float | np.ndarray = 0.0
    boundary_types: tuple[str, str, str, str] = ("dirichlet",) * 4
    normal_gradients: tuple[float, float, float, float] = (0.0,) * 4

    def _layout(self):
        """Snapshot the fixed geometry without allocating grid-sized fields."""
        if (
            isinstance(self.nx, bool)
            or isinstance(self.ny, bool)
            or not isinstance(self.nx, (int, np.integer))
            or not isinstance(self.ny, (int, np.integer))
        ):
            raise ValueError("nx and ny must be integers")
        if self.nx < 3 or self.ny < 3:
            raise ValueError("nx and ny include boundaries and must be >= 3")
        nx, ny = int(self.nx), int(self.ny)
        if nx * ny > int(np.iinfo(np.intp).max) // np.dtype(np.float64).itemsize:
            raise ValueError("Grid exceeds the addressable size of a float64 array")
        lx, ly, k = (real_scalar(getattr(self, name), name=name) for name in ("lx", "ly", "k"))
        if min(lx, ly, k) <= 0:
            raise ValueError("lx, ly and k must be finite and positive")
        if len(self.boundary_types) != 4 or any(
            t not in ("dirichlet", "neumann") for t in self.boundary_types
        ):
            raise ValueError(
                "boundary_types: four dirichlet/neumann strings, left/right/bottom/top"
            )
        if real_array(self.normal_gradients, name="normal_gradients").shape != (4,):
            raise ValueError("normal_gradients: four finite outward dT/dn values")
        return nx, ny, lx, ly, k, tuple(self.boundary_types)

    def _field_input(self, name):
        raw = np.asarray(getattr(self, name))
        if raw.ndim and raw.shape != (self.ny, self.nx):
            raise ValueError(f"{name} must be scalar or shaped (ny,nx)")
        if raw.dtype.kind not in "fiu":
            raise ValueError(f"{name} must contain real numeric values")
        return raw

    def _validate_fields(self):
        # Session construction only needs to validate the prototype. Checking
        # extrema catches NaN, infinity and overflow without a float64 grid copy.
        for name in ("source", "boundary"):
            raw = self._field_input(name)
            if raw.ndim:
                real_scalar(raw.min(), name=name)
                real_scalar(raw.max(), name=name)
            else:
                real_scalar(raw, name=name)

    def _fields(self) -> tuple[np.ndarray, np.ndarray]:
        source = real_array(self._field_input("source"), name="source")
        boundary = real_array(self._field_input("boundary"), name="boundary")
        return source, boundary

    def arrays(self, *, expand_scalars: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return contiguous float64 fields, optionally retaining zero-dimensional scalars."""
        nx, ny, *_ = self._layout()
        expand_scalars = boolean(expand_scalars, name="expand_scalars")
        source, boundary = self._fields()
        if not expand_scalars:
            return source, boundary

        def expand(value):
            return np.full((ny, nx), value.item()) if value.ndim == 0 else value

        return expand(source), expand(boundary)


@dataclass
class SolverResult:
    temperature: np.ndarray
    iterations: int
    residual_linf: float
    residual_rms: float
    elapsed_seconds: float
    converged: bool
    termination_reason: str = "unknown"
    metadata: dict = field(default_factory=dict)


class SolverConvergenceError(RuntimeError):
    """An unsuccessful solve, with its diagnostic result attached."""

    def __init__(self, result: SolverResult):
        self.result = result
        super().__init__(
            f"{result.termination_reason} after {result.iterations} iterations; "
            f"true residual={result.residual_linf:.6g}"
        )


def _initial(problem, temperature):
    if temperature is None:
        return None
    if np.shape(temperature) != (problem.ny, problem.nx):
        raise ValueError("initial_temperature must be finite and shaped (ny,nx)")
    return real_array(temperature, name="initial_temperature")


def _result(raw, method, backend, kernel, started, allow_nonconvergence):
    fields = (
        "temperature",
        "iterations",
        "residual_linf",
        "residual_rms",
        "elapsed_seconds",
        "converged",
    )
    reason = raw.get("termination_reason", "converged" if raw["converged"] else "unknown")
    metadata = {
        name: value for name, value in raw.items() if name not in (*fields, "termination_reason")
    }
    metadata.update(
        method=method,
        backend=backend,
        kernel=kernel,
        total_elapsed_seconds=perf_counter() - started,
    )
    result = SolverResult(
        **{name: raw[name] for name in fields}, termination_reason=reason, metadata=metadata
    )
    if not result.converged and not allow_nonconvergence:
        raise SolverConvergenceError(result)
    return result


def _check_layout(layout, backend, block):
    nx, ny, lx, ly, k, types = layout
    if backend == "cpu":
        if "dirichlet" not in types:
            raise ValueError("Pure Neumann problems are singular. Set a Dirichlet boundary.")
        for length, count in ((lx, nx), (ly, ny)):
            spacing = length / (count - 1)
            coefficient = k / spacing / spacing if spacing else 0.0
            if not np.isfinite(coefficient) or coefficient <= 0:
                raise ValueError("Grid spacing or conductivity is not representable")
        return block
    if any(kind != "dirichlet" for kind in types):
        raise UnsupportedConfigurationError("CUDA supports Dirichlet boundaries only")
    from .gpu import validate_cuda_layout

    return validate_cuda_layout((ny, nx), k=k, lx=lx, ly=ly, block=block)[1]


def solve(
    problem: HeatProblem,
    solver: str | None = None,
    *,
    method: str | None = None,
    backend: str | None = None,
    kernel: str | None = None,
    atol=1e-8,
    rtol=0.0,
    max_iterations=200000,
    check_every=25,
    allow_nonconvergence=False,
    block=(16, 16),
    initial_temperature=None,
) -> SolverResult:
    """Solve once; method, backend and kernel are independent choices.

    Legacy solver='cg'/'jacobi'/'cuda_naive'/'cuda_shared' remains supported.
    Use SolverSession when repeatedly solving the same geometry/material.
    """
    started = perf_counter()
    allow_nonconvergence = boolean(allow_nonconvergence, name="allow_nonconvergence")
    atol, rtol, max_iterations, check_every = solver_settings(
        atol, rtol, max_iterations, check_every
    )
    method, backend, kernel = select_backend(solver, method=method, backend=backend, kernel=kernel)
    layout = problem._layout()
    block = _check_layout(layout, backend, block)
    nx, ny, lx, ly, k, types = layout
    initial_temperature = _initial(problem, initial_temperature)
    source, boundary = problem._fields()
    if backend == "cuda_nvrtc":
        from .gpu import solve_cuda

        raw = solve_cuda(
            source,
            boundary,
            shape=(ny, nx),
            k=k,
            lx=lx,
            ly=ly,
            atol=atol,
            rtol=rtol,
            max_iterations=max_iterations,
            check_every=check_every,
            block=block,
            shared=kernel == "shared",
            initial_temperature=initial_temperature,
        )
    else:
        native = load_native()
        arguments = (
            nx,
            ny,
            lx,
            ly,
            k,
            source,
            boundary,
            method,
            atol,
            rtol,
            max_iterations,
            check_every,
            types,
            problem.normal_gradients,
        )
        if backend == "cpu":
            raw = native.solve(*arguments, initial_temperature=initial_temperature)
        else:
            if not getattr(native, "native_cuda_available", False):
                raise BackendUnavailableError(
                    "The installed extension was built without native CUDA"
                )
            raw = native.solve_cuda(
                *arguments,
                block_x=int(block[0]),
                block_y=int(block[1]),
                shared=kernel == "shared",
                initial_temperature=initial_temperature,
            )
    return _result(raw, method, backend, kernel, started, allow_nonconvergence)


class SolverSession:
    """Reusable buffers for one geometry, material and boundary-type layout.

    Source terms, boundary values and normal gradients may change between calls.
    Sessions are synchronous and reject concurrent use of the same instance.
    """

    def __init__(
        self,
        problem: HeatProblem,
        *,
        method="cg",
        backend="cpu",
        kernel=None,
        block=(16, 16),
        warm_start=True,
    ):
        self._method, self._backend, self._kernel = select_backend(
            method=method, backend=backend, kernel=kernel
        )
        if self.backend == "cuda_native":
            raise UnsupportedConfigurationError(
                "Reusable sessions support cpu and cuda_nvrtc backends"
            )
        self.problem = problem
        self._warm_start = boolean(warm_start, name="warm_start")
        self._signature = problem._layout()
        self._block = tuple(_check_layout(self._signature, self.backend, block))
        nx, ny, lx, ly, k, types = self._signature
        problem._validate_fields()
        self._lock = threading.Lock()
        self._closed = False
        if self.backend == "cpu":
            self._workspace = load_native().SolverSession(nx, ny, lx, ly, k, types)
        else:
            from .gpu import CudaWorkspace

            self._workspace = CudaWorkspace(
                (ny, nx),
                k=k,
                lx=lx,
                ly=ly,
                block=self.block,
                shared=self.kernel == "shared",
            )

    @property
    def method(self) -> str:
        return self._method

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def kernel(self) -> str | None:
        return self._kernel

    @property
    def block(self) -> tuple[int, int]:
        return self._block

    @property
    def warm_start(self) -> bool:
        return self._warm_start

    def solve(
        self,
        problem=None,
        *,
        atol=1e-8,
        rtol=0.0,
        max_iterations=200000,
        check_every=25,
        initial_temperature=None,
        warm_start=None,
        allow_nonconvergence=False,
    ) -> SolverResult:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("SolverSession is already in use")
        try:
            if self._closed:
                raise RuntimeError("SolverSession is closed")
            started = perf_counter()
            allow_nonconvergence = boolean(allow_nonconvergence, name="allow_nonconvergence")
            atol, rtol, max_iterations, check_every = solver_settings(
                atol, rtol, max_iterations, check_every
            )
            problem = self.problem if problem is None else problem
            if problem._layout() != self._signature:
                raise ValueError(
                    "Session geometry, conductivity or boundary types changed; create a new session"
                )
            initial_temperature = _initial(problem, initial_temperature)
            warm = self.warm_start if warm_start is None else boolean(warm_start, name="warm_start")
            source, boundary = problem._fields()
            if self.backend == "cpu":
                raw = self._workspace.solve(
                    source,
                    boundary,
                    solver=self.method,
                    atol=atol,
                    rtol=rtol,
                    max_iterations=max_iterations,
                    check_every=check_every,
                    normal_gradients=problem.normal_gradients,
                    initial_temperature=initial_temperature,
                    warm_start=warm,
                )
            else:
                raw = self._workspace.solve(
                    source,
                    boundary,
                    atol=atol,
                    rtol=rtol,
                    max_iterations=max_iterations,
                    check_every=check_every,
                    initial_temperature=initial_temperature,
                    warm_start=warm,
                )
            return _result(
                raw, self.method, self.backend, self.kernel, started, allow_nonconvergence
            )
        finally:
            self._lock.release()

    def close(self) -> None:
        """Wait for an active call, release buffers and reject subsequent solves."""
        with self._lock:
            self._workspace = None
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("SolverSession is closed")
        return self

    def __exit__(self, *args):
        self.close()
