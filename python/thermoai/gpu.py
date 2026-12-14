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
            for name in ("jacobi_naive", "jacobi_shared", "residual_reduce")
        }
    except Exception as exc:
        # CuPy exposes different exception classes for loader, driver and JIT
        # failures. Preserve the original diagnostic and never silently fall back.
        raise GPUUnavailableError(f"CUDA kernel compilation failed: {exc}") from exc


def _pair(values, name, minimum):
    message = f"{name} must contain two integer dimensions >= {minimum}"
    try:
        first, second = values
    except (TypeError, ValueError) as exc:
        raise ValueError(message) from exc
    for value in (first, second):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(message)
    # Python integers avoid overflow in products and launch-size arithmetic.
    return int(first), int(second)


def validate_cuda_layout(shape, *, k=1.0, lx=1.0, ly=1.0, block=(16, 16)):
    """Check both CUDA backends' grid and stencil before array or device allocation."""
    shape = _pair(shape, "shape", 3)
    if math.prod(shape) > np.iinfo(np.int32).max:
        raise ValueError("Grid exceeds CUDA integer indexing")
    block = _pair(block, "block", 1)
    if math.prod(block) > 1024:
        raise ValueError("block product must not exceed 1024")
    ny, nx = shape
    if (ny - 1) // block[1] + 1 > 65535:
        raise ValueError("Grid exceeds CUDA y-axis launch limit")
    k, lx, ly = (real_scalar(v, name=name) for name, v in (("k", k), ("lx", lx), ("ly", ly)))
    if min(k, lx, ly) <= 0:
        raise ValueError("k, lx and ly must be finite and positive")
    dx, dy = lx / (nx - 1), ly / (ny - 1)
    try:
        cx, cy = k / dx / dx, k / dy / dy
        diagonal = 2 * (cx + cy)
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(
            "Grid spacing or conductivity produces unrepresentable coefficients"
        ) from exc
    if not all(math.isfinite(v) and v > 0 for v in (cx, cy, diagonal)):
        raise ValueError("Grid spacing or conductivity produces unrepresentable coefficients")
    return shape, block, k, lx, ly, (cx, cy, diagonal)


def _fields(source, boundary, shape):
    source, boundary = np.asarray(source), np.asarray(boundary)
    if source.shape not in ((), shape) or boundary.shape not in ((), shape):
        raise ValueError("source and boundary must be scalars or match the workspace shape")
    return real_array(source, name="source"), real_array(boundary, name="boundary")


class CudaWorkspace:
    """Reusable double-precision CUDA buffers for one grid and material."""

    def __init__(self, shape, *, k=1.0, lx=1.0, ly=1.0, block=(16, 16), shared=False):
        shared = boolean(shared, name="shared")
        shape, block, k, lx, ly, stencil = validate_cuda_layout(
            shape, k=k, lx=lx, ly=ly, block=block
        )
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
        self.partial = self.cp.empty((2, self.reduce_blocks), dtype=self.cp.float64)
        self.partial_sum, self.partial_max = self.partial[0], self.partial[1]
        cx, cy, diagonal = stencil
        self.geometry = (np.int32(nx), np.int32(ny), np.float64(cx), np.float64(cy))
        self.arguments = (*self.geometry, np.float64(diagonal))
        self._last_temperature = None
        self._lock = threading.Lock()

    def _norms(self):
        ny, nx = self.shape
        self.kernels["residual_reduce"](
            (self.reduce_blocks,),
            (256,),
            (self.old, self.source, self.partial_sum, self.partial_max, *self.geometry),
        )
        sums, maxima = self.cp.asnumpy(self.partial)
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
            source, boundary = _fields(source, boundary, self.shape)
            atol, rtol, max_iterations, check_every = solver_settings(
                atol, rtol, max_iterations, check_every
            )
            warm_start = boolean(warm_start, name="warm_start")
            if initial_temperature is not None:
                if np.shape(initial_temperature) != self.shape:
                    raise ValueError(
                        "initial_temperature must be finite and match the workspace shape"
                    )
                initial = real_array(initial_temperature, name="initial_temperature", copy=True)
            elif warm_start and self._last_temperature is not None:
                # Only edges are overwritten before a solve. A failed solve leaves
                # the cached interior intact and every solve reinstates its edges.
                initial = self._last_temperature
            else:
                initial = np.zeros(self.shape, dtype=np.float64)
            if boundary.ndim == 0:
                initial[0, :] = initial[-1, :] = boundary.item()
                initial[:, 0] = initial[:, -1] = boundary.item()
            else:
                initial[0, :], initial[-1, :] = boundary[0, :], boundary[-1, :]
                initial[:, 0], initial[:, -1] = boundary[:, 0], boundary[:, -1]
            started = perf_counter()
            with self.cp.cuda.Device(self.device_id):
                self.old.set(initial)
                self.cp.copyto(self.new, self.old)
                if source.ndim == 0:
                    self.source.fill(source.item())
                else:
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
                # Initial convergence and every loop exit already have current norms.
                temperature = self.cp.asnumpy(self.old)
                loop_seconds = self.cp.cuda.get_elapsed_time(event_start, event_end) / 1000
            if not np.isfinite(temperature).all():
                raise ArithmeticError("Non-finite CUDA solution")
            converged = maximum <= threshold
            # Reuse our input buffer without aliasing the array returned to the caller.
            np.copyto(initial, temperature)
            self._last_temperature = initial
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
    shape=None,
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
    if boundary_types is not None and (
        len(boundary_types) != 4 or any(t != "dirichlet" for t in boundary_types)
    ):
        raise ValueError("CUDA requires four Dirichlet boundaries")
    if shape is None:
        shape = np.shape(source) or np.shape(boundary)
    shape, block, k, lx, ly, _ = validate_cuda_layout(shape, k=k, lx=lx, ly=ly, block=block)
    source, boundary = _fields(source, boundary, shape)
    started = perf_counter()
    workspace = CudaWorkspace(shape, k=k, lx=lx, ly=ly, block=block, shared=shared)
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
