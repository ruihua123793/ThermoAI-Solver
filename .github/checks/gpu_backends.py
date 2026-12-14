"""Compare the native CUDA and NVRTC backends with analytic solutions."""

import numpy as np

from thermoai import HeatProblem, SolverSession, capabilities, solve

devices = capabilities(check_runtime=True)
boundary = np.full((3, 3), 1e-7)
boundary[1, 0], boundary[1, 2] = 1e10, -1e10
case = HeatProblem(nx=3, ny=3, boundary=boundary)
initial = np.full((3, 3), 1e-7)
reference = solve(case, initial_temperature=initial, atol=1e-12)
np.testing.assert_allclose(reference.temperature[1, 1], 5e-8, rtol=1e-12)

# Exercise interior points, edge tiles, block reduction and both stopping paths.
xx, yy = np.meshgrid(np.linspace(0, 1, 19), np.linspace(0, 1, 17))
exact = xx + 2 * yy
linear = HeatProblem(nx=19, ny=17, boundary=exact)
for backend in ("cuda_native", "cuda_nvrtc"):
    assert devices[backend]["available"], devices[backend]
    for kernel in ("global", "shared"):
        options = dict(method="jacobi", backend=backend, kernel=kernel)
        result = solve(case, initial_temperature=initial, check_every=1, atol=1e-12, **options)
        assert result.iterations == 1
        np.testing.assert_allclose(result.metadata["initial_residual_linf"], 8e-7, rtol=1e-12)
        np.testing.assert_allclose(result.temperature, reference.temperature, rtol=1e-12)
        exact_start = solve(case, initial_temperature=result.temperature, atol=1e-12, **options)
        assert exact_start.iterations == 0 and exact_start.residual_linf <= 1e-12
        field = solve(linear, atol=1e-8, check_every=17, **options)
        np.testing.assert_allclose(field.temperature, exact, atol=1e-8, rtol=0)
        forced = solve(linear, max_iterations=1, allow_nonconvergence=True, **options)
        assert not forced.converged and forced.iterations == 1
        t = forced.temperature
        r = (t[1:-1, :-2] + t[1:-1, 2:] - 2 * t[1:-1, 1:-1]) * 18**2
        r += (t[:-2, 1:-1] + t[2:, 1:-1] - 2 * t[1:-1, 1:-1]) * 16**2
        np.testing.assert_allclose(forced.residual_linf, np.abs(r).max(), rtol=1e-12)
        np.testing.assert_allclose(forced.residual_rms, np.sqrt(np.mean(r**2)), rtol=1e-12)

p = HeatProblem(nx=3, ny=3, source=16.0)
with SolverSession(p, method="jacobi", backend="cuda_nvrtc") as session:
    warm = session.solve(check_every=1)
    warm.temperature.fill(-1)
    assert session.solve().iterations == 0
    p.boundary = 2.0
    updated = session.solve(check_every=1)
    np.testing.assert_allclose(updated.temperature[1, 1], 3.0)
    np.testing.assert_allclose(warm.temperature, -1.0)
