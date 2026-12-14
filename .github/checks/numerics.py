"""Public wheel behavior, checked without importing the source tree or optional ML libraries."""

import os
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import numpy as np

from thermoai import HeatProblem, SolverSession, __version__, _thermoai, capabilities, solve
from thermoai.contracts import InputSpec
from thermoai.dataset import encode_problem
from thermoai.gpu import CudaWorkspace

project = Path(__file__).resolve().parents[2] / "pyproject.toml"
with project.open("rb") as stream:
    assert __version__ == tomllib.load(stream)["project"]["version"]
if os.getenv("GITHUB_REF_TYPE") == "tag":
    assert os.environ["GITHUB_REF_NAME"] == "v" + __version__

x, y = np.meshgrid(np.linspace(0, 1, 17), np.linspace(0, 1, 13))
expected = x + 2 * y
problem = HeatProblem(nx=17, ny=13, boundary=expected)
result = solve(problem, method="cg", backend="cpu", atol=1e-8)
assert result.converged and result.termination_reason == "converged"
assert np.max(np.abs(result.temperature - expected)) < 1e-8
with SolverSession(problem) as session:
    first = session.solve(atol=1e-8)
    second = session.solve(atol=1e-8)
    assert first.converged and second.iterations == 0
    np.testing.assert_allclose(first.temperature, second.temperature)
assert capabilities()["cpu"]["available"] is True
assert "torch" not in sys.modules and "cupy" not in sys.modules

for field in ("source", "boundary"):
    try:
        solve(HeatProblem(nx=3, ny=3, **{field: np.full((3, 3), 1 + 7j)}))
    except ValueError:
        pass
    else:
        raise AssertionError(f"Complex {field} accepted")
try:
    _thermoai.solve(3, 3, 1, 1, 1, np.full((3, 3), 1 + 7j), np.zeros((3, 3)))
except ValueError:
    pass
else:
    raise AssertionError("Native binding discarded imaginary data")

for source in (1e-200, 1e200):
    tiny = HeatProblem(nx=3, ny=3, source=source)
    scaled = solve(tiny, method="cg", atol=abs(source) * 1e-10)
    assert scaled.converged
    np.testing.assert_allclose(scaled.temperature[1, 1], source / 16,
                               rtol=1e-10, atol=0)
for settings in ({"allow_nonconvergence": "false"}, {"atol": True},
                 {"atol": np.array([1e-8])}):
    try:
        solve(HeatProblem(nx=3, ny=3), **settings)
    except ValueError:
        pass
    else:
        raise AssertionError(f"Invalid settings accepted: {settings}")
for length in (1e-10, 2e-154):
    thin = HeatProblem(nx=3, ny=3, lx=length, boundary=1.,
                       boundary_types=("neumann", "neumann", "dirichlet", "dirichlet"))
    np.testing.assert_allclose(solve(thin, atol=1e-8).temperature, 1.)
cancellation = HeatProblem(
    nx=3, ny=3, lx=1e-10, source=1.,
    boundary_types=("neumann", "neumann", "dirichlet", "dirichlet"),
    normal_gradients=(1e10, -1e10, 0., 0.))
np.testing.assert_allclose(solve(cancellation, atol=1e-8).temperature[1, 1], .125)
for conductivity, source, expected_center in (
    (6.25e-302, 1e-200, 1e100), (6.25e298, 1e200, 1e-100),
):
    extreme = HeatProblem(nx=3, ny=3, k=conductivity, source=source)
    result = solve(extreme, atol=abs(source) * 1e-10)
    np.testing.assert_allclose(result.temperature[1, 1], expected_center, rtol=1e-10, atol=0)
corner = HeatProblem(nx=3, ny=3, k=1e-308, boundary=1e308,
                     boundary_types=("neumann", "dirichlet", "neumann", "dirichlet"))
np.testing.assert_allclose(solve(corner, atol=1e-10).temperature, 1e308)

mutable = HeatProblem(nx=3, ny=3, k=np.array(1.))
with SolverSession(mutable) as session:
    session.solve()
    mutable.k[...] = 2.
    try:
        session.solve()
    except ValueError:
        pass
    else:
        raise AssertionError("Session accepted changed mutable conductivity")

spec = InputSpec(domain=(0., 1e-10, 0., 1e-10))
fields = encode_problem(HeatProblem(nx=5, ny=5, lx=1e-10, ly=1e-10), input_spec=spec)
fields[4:] = 0.
try:
    spec.validate(fields[None])
except ValueError:
    pass
else:
    raise AssertionError("Tiny domain accepted zero coordinate channels")

with patch("thermoai.gpu._cupy", side_effect=AssertionError("Invalid layout initialized CUDA")):
    for integer in (int, np.int64, np.uint64):
        for arguments in (
            {"shape": (integer(2**32), integer(2**32))},
            {"shape": (3, 3), "block": (integer(2**32), integer(2**32))},
        ):
            try:
                CudaWorkspace(**arguments)
            except ValueError:
                pass
            else:
                raise AssertionError("Oversized CUDA configuration accepted")

# This 4x3 grid has two interior values. The horizontal terms cancel exactly.
# Both vertical faces contribute -4 per node at the initial temperature.
thin = HeatProblem(
    nx=4, ny=3, lx=3e-10,
    boundary_types=("neumann", "neumann", "dirichlet", "dirichlet"),
)
for method in ("cg", "jacobi"):
    result = solve(
        thin, method=method, initial_temperature=np.ones((3, 4)),
        max_iterations=1, allow_nonconvergence=True,
    )
    assert result.metadata["initial_residual_linf"] == 8
    assert result.iterations == 1
    if method == "cg":
        assert result.converged
        np.testing.assert_allclose(result.temperature, 0, atol=1e-14)
    else:
        assert not result.converged and result.residual_linf == 8
thin.boundary = 1.0
anchored = solve(thin, method="cg", max_iterations=2)
np.testing.assert_allclose(anchored.temperature, 1.0, rtol=1e-14)
thin.boundary = 0.0

# Check the stencil against a closed form, independent of either CPU algorithm.
boundary = np.full((3, 3), 1e-7)
boundary[1, 0], boundary[1, 2] = 1e10, -1e10
for method in ("cg", "jacobi"):
    result = solve(
        HeatProblem(nx=3, ny=3, boundary=boundary), method=method,
        initial_temperature=np.full((3, 3), 1e-7), check_every=1, max_iterations=2,
    )
    np.testing.assert_allclose(result.metadata["initial_residual_linf"], 8e-7, rtol=1e-12)
    np.testing.assert_allclose(result.temperature[1, 1], 5e-8, rtol=1e-12)

# No arrays, native module or CUDA context should be needed to reject bad layouts.
early = AssertionError("Invalid geometry reached field conversion or backend initialization")
with (
    patch.object(HeatProblem, "_fields", side_effect=early),
    patch.object(HeatProblem, "_validate_fields", side_effect=early),
    patch("thermoai.solver.load_native", side_effect=early),
    patch("thermoai.gpu._cupy", side_effect=early),
    patch("thermoai.solver.np.full", side_effect=early),
):
    for backend in ("cuda_nvrtc", "cuda_native"):
        for grid, block in (
            (HeatProblem(nx=65536, ny=65536), (16, 16)),
            (HeatProblem(nx=3, ny=65536), (16, 1)),
            (HeatProblem(), (64, 64)),
            (thin, (16, 16)),
        ):
            with np.testing.assert_raises(ValueError):
                solve(grid, method="jacobi", backend=backend, block=block)
            with np.testing.assert_raises(ValueError):
                SolverSession(grid, method="jacobi", backend=backend, block=block)

# Session scalars go directly into reusable buffers, while arrays() remains public.
p = HeatProblem(nx=3, ny=3, source=16.0)
with patch("thermoai.solver.np.full", side_effect=AssertionError("Expanded scalar")):
    with SolverSession(p) as session:
        first = session.solve()
        p.source = np.zeros((3, 3))
        p.boundary = np.array(2.0)
        second = session.solve()
        p.source = 16.0
        third = session.solve()
        with patch.object(HeatProblem, "_fields", side_effect=early):
            with np.testing.assert_raises(ValueError):
                session.solve(HeatProblem(nx=65536, ny=65536))
np.testing.assert_allclose(
    [output.temperature[1, 1] for output in (first, second, third)], [1, 2, 3]
)
for array in p.arrays():
    assert array.shape == (3, 3) and array.flags.c_contiguous and array.dtype == np.float64
assert all(field.ndim == 0 for field in p.arrays(expand_scalars=False))
for source in (np.nan, np.full((3, 3), np.inf), np.full((3, 3), 1j)):
    with np.testing.assert_raises(ValueError):
        SolverSession(HeatProblem(nx=3, ny=3, source=source))
assert "torch" not in sys.modules and "cupy" not in sys.modules
