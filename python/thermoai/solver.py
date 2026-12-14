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

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Validate physical inputs and return contiguous double-precision fields."""
        if (
            isinstance(self.nx, bool)
            or isinstance(self.ny, bool)
            or not isinstance(self.nx, (int, np.integer))
            or not isinstance(self.ny, (int, np.integer))
        ):
            raise ValueError("nx and ny must be integers")
        if self.nx < 3 or self.ny < 3:
            raise ValueError("nx and ny include boundaries and must be >= 3")
        parameters = [real_scalar(getattr(self, name), name=name) for name in ("lx", "ly", "k")]
        if min(parameters) <= 0:
            raise ValueError("lx, ly and k must be finite and positive")
        arrays = []
        for name in ("source", "boundary"):
            values = real_array(getattr(self, name), name=name)
            if values.ndim == 0:
                values = np.full((self.ny, self.nx), values.item())
            if values.shape != (self.ny, self.nx):
                raise ValueError(f"{name} must be finite and shaped (ny,nx)")
            arrays.append(np.ascontiguousarray(values))
        if len(self.boundary_types) != 4 or any(
            t not in ("dirichlet", "neumann") for t in self.boundary_types
        ):
            raise ValueError(
                "boundary_types: four dirichlet/neumann strings, left/right/bottom/top"
            )
        if real_array(self.normal_gradients, name="normal_gradients").shape != (4,):
            raise ValueError("normal_gradients: four finite outward dT/dn values")
        return arrays[0], arrays[1]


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
    values = real_array(temperature, name="initial_temperature")
    if values.shape != (problem.ny, problem.nx):
        raise ValueError("initial_temperature must be finite and shaped (ny,nx)")
    return values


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


def _check_boundaries(problem, backend):
    if backend != "cpu" and any(kind != "dirichlet" for kind in problem.boundary_types):
        raise UnsupportedConfigurationError("CUDA supports Dirichlet boundaries only")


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
    source, boundary = problem.arrays()
    initial_temperature = _initial(problem, initial_temperature)
    _check_boundaries(problem, backend)
    if backend == "cuda_nvrtc":
        from .gpu import solve_cuda

        raw = solve_cuda(
            source,
            boundary,
            k=problem.k,
            lx=problem.lx,
            ly=problem.ly,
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
            problem.nx,
            problem.ny,
            problem.lx,
            problem.ly,
            problem.k,
            source,
            boundary,
            method,
            atol,
            rtol,
            max_iterations,
            check_every,
            problem.boundary_types,
            problem.normal_gradients,
        )
        if backend == "cpu":
            raw = native.solve(*arguments, initial_temperature=initial_temperature)
        else:
            if not getattr(native, "native_cuda_available", False):
                raise BackendUnavailableError(
                    "The installed extension was built without native CUDA"
                )
            if len(block) != 2 or any(
                isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in block
            ):
                raise ValueError("block must contain two positive integers")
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
        problem.arrays()
        _check_boundaries(problem, self.backend)
        if self.backend == "cuda_native":
            raise UnsupportedConfigurationError(
                "Reusable sessions support cpu and cuda_nvrtc backends"
            )
        self.problem = problem
        self._block = tuple(block)
        self._warm_start = boolean(warm_start, name="warm_start")
        self._signature = self._problem_signature(problem)
        self._lock = threading.Lock()
        self._closed = False
        if self.backend == "cpu":
            self._workspace = load_native().SolverSession(
                problem.nx, problem.ny, problem.lx, problem.ly, problem.k, problem.boundary_types
            )
        else:
            from .gpu import CudaWorkspace

            self._workspace = CudaWorkspace(
                (problem.ny, problem.nx),
                k=problem.k,
                lx=problem.lx,
                ly=problem.ly,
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

    @staticmethod
    def _problem_signature(problem):
        return (
            int(problem.nx),
            int(problem.ny),
            real_scalar(problem.lx, name="lx"),
            real_scalar(problem.ly, name="ly"),
            real_scalar(problem.k, name="k"),
            tuple(problem.boundary_types),
        )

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
            source, boundary = problem.arrays()
            if self._problem_signature(problem) != self._signature:
                raise ValueError(
                    "Session geometry, conductivity or boundary types changed; create a new session"
                )
            initial_temperature = _initial(problem, initial_temperature)
            warm = self.warm_start if warm_start is None else boolean(warm_start, name="warm_start")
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
