"""Float64 CUDA Jacobi using the packaged CUDA C++ kernels and NVRTC."""

from __future__ import annotations

import math
import os
import tempfile
import threading
import warnings
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from ._validation import boolean, real_array, real_scalar, solver_settings
from .backends import BackendUnavailableError


class GPUUnavailableError(BackendUnavailableError):
    """CuPy, the driver, or a CUDA device is unavailable."""


@lru_cache(maxsize=1)
def _cupy():
    os.environ.setdefault("CUPY_CACHE_DIR", str(Path(tempfile.gettempdir()) / "thermoai" / "cupy"))
    try:
        # CuPy 14 deliberately reports no single toolkit root for CUDA 12's
        # split runtime wheels, even when pathfinder loads NVRTC successfully.
        # Ignore only that import-time advisory; device/library failures still
        # raise normally and no CPU fallback is selected.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"CUDA path could not be detected\..*",
                category=UserWarning,
                module=r"cupy\._environment",
            )
            import cupy as cp

            if cp.cuda.runtime.getDeviceCount() < 1:
                raise GPUUnavailableError("No CUDA device is visible")
        return cp
    except GPUUnavailableError:
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        raise GPUUnavailableError(
            'CUDA unavailable; install optional dependency "cupy-cuda12x[ctk]" '
            f"and a compatible NVIDIA driver: {exc}"
        ) from exc


def gpu_environment():
    cp = _cupy()
    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    name = properties["name"]
    if isinstance(name, bytes):
        name = name.decode()
    return {
        "device": name,
        "device_id": cp.cuda.Device().id,
        "compute_capability": cp.cuda.Device().compute_capability,
        "total_memory_bytes": int(properties["totalGlobalMem"]),
        "cupy_version": cp.__version__,
        "cuda_runtime_version": cp.cuda.runtime.runtimeGetVersion(),
        "cuda_driver_version": cp.cuda.runtime.driverGetVersion(),
        "backend": "CuPy RawKernel NVRTC; shared native CUDA C++ source",
    }


@lru_cache(maxsize=1)
def _kernels():
    cp = _cupy()
    directory = Path(__file__).resolve().parent / "kernels"
    sources = (directory / "jacobi_kernels.cuh", directory / "jacobi_shared.cuh")
    for source_path in sources:
        if not source_path.is_file():
            raise FileNotFoundError(f"Packaged CUDA kernel is missing: {source_path}")
    # Concatenation avoids NVRTC include-path issues on Unicode Windows paths.
    code = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    try:
        module = cp.RawModule(code=code, backend="nvrtc", options=("--std=c++11",))
        return {
            name: module.get_function(name)
            for name in ("jacobi_naive", "jacobi_shared", "residual_field", "residual_reduce")
        }
    except Exception as exc:
        # CuPy exposes different exception classes for loader, driver and JIT
        # failures. Preserve the original diagnostic and never silently fall back.
        raise GPUUnavailableError(f"CUDA kernel compilation failed: {exc}") from exc


def _validate(source, boundary, k, lx, ly, block):
    source = real_array(source, name="source")
    boundary = real_array(boundary, name="boundary")
    if source.ndim != 2 or min(source.shape) < 3 or boundary.shape != source.shape:
        raise ValueError("source and boundary must have equal 2D shape (ny,nx), both >=3")
    if source.size > np.iinfo(np.int32).max:
        raise ValueError("Grid exceeds CUDA kernel integer indexing")
    if any(real_scalar(v, name=name) <= 0 for name, v in (("k", k), ("lx", lx), ("ly", ly))):
        raise ValueError("k, lx, ly must be finite and positive")
    if (
        len(block) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0 for v in block)
        or math.prod(int(v) for v in block) > 1024
    ):
        raise ValueError("block must contain two positive integers, product <=1024")
    return source, boundary


def _stencil(shape, k, lx, ly):
    ny, nx = shape
    try:
        ax, ay = ((nx - 1) / lx) ** 2, ((ny - 1) / ly) ** 2
        inverse_k = 1 / k
        inverse_diagonal = 1 / (2 * (ax + ay))
        values = (ax, ay, inverse_k, inverse_diagonal, k * ax, k * ay, k * (2 * (ax + ay)))
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(
            "Grid spacing or conductivity produces unrepresentable coefficients"
        ) from exc
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("Grid spacing or conductivity produces unrepresentable coefficients")
    return ax, ay, inverse_k, inverse_diagonal


class CudaWorkspace:
    """Reusable double-precision CUDA buffers for one grid and material."""

    def __init__(self, shape, *, k=1.0, lx=1.0, ly=1.0, block=(16, 16), shared=False):
        shared = boolean(shared, name="shared")
        if len(shape) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 3 for v in shape
        ):
            raise ValueError("shape must contain two integer dimensions >=3")
        # NumPy fixed-width integers can wrap in math.prod or launch-size
        # arithmetic. Normalize validated dimensions before doing either.
        shape = tuple(int(v) for v in shape)
        if math.prod(shape) > np.iinfo(np.int32).max:
            raise ValueError("Grid exceeds CUDA integer indexing")
        k, lx, ly = (real_scalar(v, name=name) for name, v in (("k", k), ("lx", lx), ("ly", ly)))
        if min(k, lx, ly) <= 0:
            raise ValueError("k, lx and ly must be finite and positive")
        if len(block) != 2 or any(
            isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1 for v in block
        ):
            raise ValueError("block must contain two positive integers")
        block = tuple(int(v) for v in block)
        if math.prod(block) > 1024:
            raise ValueError("block product must not exceed 1024")
        self.ax, self.ay, inverse_k, inverse_diagonal = _stencil(shape, k, lx, ly)
        self.cp = _cupy()
        self.device_id = self.cp.cuda.Device().id
        self.shape = shape
        self.k, self.lx, self.ly = k, lx, ly
        self.block = block
        self.shared = shared
        properties = self.cp.cuda.runtime.getDeviceProperties(self.device_id)
        if math.prod(block) > properties["maxThreadsPerBlock"] or any(
            block[i] > properties["maxThreadsDim"][i] for i in range(2)
        ):
            raise ValueError("Block exceeds device limits")
        ny, nx = self.shape
        self.grid = ((nx + block[0] - 1) // block[0], (ny + block[1] - 1) // block[1])
        if any(self.grid[i] > properties["maxGridSize"][i] for i in range(2)):
            raise ValueError("Grid exceeds device launch limits")
        self.shared_bytes = (block[0] + 2) * (block[1] + 2) * 8 if shared else 0
        if self.shared_bytes > properties["sharedMemPerBlock"]:
            raise ValueError("Shared tile exceeds device memory limits")
        self.kernels = _kernels()
        self.old = self.cp.empty(self.shape, dtype=self.cp.float64)
        self.new = self.cp.empty(self.shape, dtype=self.cp.float64)
        self.source = self.cp.empty(self.shape, dtype=self.cp.float64)
        self.reduce_blocks = min((nx * ny + 255) // 256, 1024)
        self.partial_sum = self.cp.empty(self.reduce_blocks, dtype=self.cp.float64)
        self.partial_max = self.cp.empty(self.reduce_blocks, dtype=self.cp.float64)
        self.arguments = (
            np.int32(nx),
            np.int32(ny),
            np.float64(self.ax),
            np.float64(self.ay),
            np.float64(inverse_k),
            np.float64(inverse_diagonal),
        )
        self._last_temperature = None
        self._lock = threading.Lock()

    def _norms(self):
        ny, nx = self.shape
        self.kernels["residual_reduce"](
            (self.reduce_blocks,),
            (256,),
            (
                self.old,
                self.source,
                self.partial_sum,
                self.partial_max,
                np.int32(nx),
                np.int32(ny),
                np.float64(self.ax),
                np.float64(self.ay),
                np.float64(self.k),
            ),
        )
        maxima = self.cp.asnumpy(self.partial_max)
        sums = self.cp.asnumpy(self.partial_sum)
        if not np.isfinite(maxima).all() or not np.isfinite(sums).all():
            raise ArithmeticError("Non-finite CUDA residual")
        maximum = float(np.max(maxima))
        scaled_sum = float(np.sum(sums * (maxima / maximum) ** 2)) if maximum else 0.0
        rms = maximum * math.sqrt(scaled_sum / ((nx - 2) * (ny - 2)))
        if not math.isfinite(rms):
            raise ArithmeticError("Non-finite CUDA residual")
        return maximum, rms

    def solve(
        self,
        source,
        boundary,
        *,
        atol=1e-8,
        rtol=0.0,
        max_iterations=200000,
        check_every=100,
        initial_temperature=None,
        warm_start=False,
    ):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("CudaWorkspace is already in use")
        try:
            source, boundary = _validate(source, boundary, self.k, self.lx, self.ly, self.block)
            if source.shape != self.shape:
                raise ValueError("Workspace shape changed; create a new workspace")
            atol, rtol, max_iterations, check_every = solver_settings(
                atol, rtol, max_iterations, check_every
            )
            warm_start = boolean(warm_start, name="warm_start")
            if initial_temperature is None and warm_start:
                initial_temperature = self._last_temperature
            if initial_temperature is None:
                initial = np.zeros(self.shape, dtype=np.float64)
            else:
                initial = real_array(initial_temperature, name="initial_temperature", copy=True)
                if initial.shape != self.shape:
                    raise ValueError(
                        "initial_temperature must be finite and match the workspace shape"
                    )
            initial[0, :], initial[-1, :] = boundary[0, :], boundary[-1, :]
            initial[:, 0], initial[:, -1] = boundary[:, 0], boundary[:, -1]
            started = perf_counter()
            with self.cp.cuda.Device(self.device_id):
                self.old.set(initial)
                self.new.set(initial)
                self.source.set(source)
                initial_residual, rms = self._norms()
                maximum = initial_residual
                threshold = atol + rtol * initial_residual
                if not math.isfinite(threshold):
                    raise ValueError("Stopping threshold overflow")
                event_start, event_end = self.cp.cuda.Event(), self.cp.cuda.Event()
                event_start.record()
                iterations = 0
                kernel = self.kernels["jacobi_shared" if self.shared else "jacobi_naive"]
                if maximum > threshold:
                    for iterations in range(1, max_iterations + 1):
                        kernel(
                            self.grid,
                            self.block,
                            (self.old, self.new, self.source, *self.arguments),
                            shared_mem=self.shared_bytes,
                        )
                        self.old, self.new = self.new, self.old
                        if iterations % check_every == 0 or iterations == max_iterations:
                            maximum, rms = self._norms()
                            if maximum <= threshold:
                                break
                event_end.record()
                event_end.synchronize()
                maximum, rms = self._norms()
                temperature = self.cp.asnumpy(self.old)
                loop_seconds = self.cp.cuda.get_elapsed_time(event_start, event_end) / 1000
            if not np.isfinite(temperature).all():
                raise ArithmeticError("Non-finite CUDA solution")
            converged = maximum <= threshold
            self._last_temperature = temperature.copy()
            return {
                "temperature": temperature,
                "iterations": iterations,
                "converged": converged,
                "termination_reason": "converged" if converged else "max_iterations",
                "residual_linf": maximum,
                "residual_rms": rms,
                "initial_residual_linf": initial_residual,
                "stopping_threshold": threshold,
                "elapsed_seconds": perf_counter() - started,
                "gpu_loop_seconds": loop_seconds,
                "backend": "cuda_nvrtc",
                "workspace_reused": True,
                "timing_scope": "Transfers, iteration, residuals and final host copy; excludes workspace allocation/JIT",
            }
        finally:
            self._lock.release()


def solve_cuda(
    source,
    boundary,
    *,
    k=1.0,
    lx=1.0,
    ly=1.0,
    atol=1e-8,
    rtol=0.0,
    max_iterations=200000,
    check_every=100,
    block=(16, 16),
    shared=False,
    boundary_types=None,
    initial_temperature=None,
):
    """One-shot CUDA Jacobi; use CudaWorkspace to reuse device allocations."""
    source, boundary = _validate(source, boundary, k, lx, ly, block)
    if boundary_types is not None and (
        len(boundary_types) != 4 or any(t != "dirichlet" for t in boundary_types)
    ):
        raise ValueError("CUDA requires four Dirichlet boundaries")
    started = perf_counter()
    workspace = CudaWorkspace(source.shape, k=k, lx=lx, ly=ly, block=block, shared=shared)
    result = workspace.solve(
        source,
        boundary,
        atol=atol,
        rtol=rtol,
        max_iterations=max_iterations,
        check_every=check_every,
        initial_temperature=initial_temperature,
    )
    result.update(
        elapsed_seconds=perf_counter() - started,
        workspace_reused=False,
        timing_scope="Workspace allocation/JIT, transfers, iteration, residuals and final host copy",
    )
    return result
