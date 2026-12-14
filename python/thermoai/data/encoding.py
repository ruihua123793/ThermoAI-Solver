"""Encode a physical problem on the regular grid declared by an input contract."""

from __future__ import annotations

import math

import numpy as np

from ..contracts import CHANNELS, InputSpec
from ..solver import HeatProblem


def encode_problem(problem: HeatProblem, *, input_spec: InputSpec | None = None) -> np.ndarray:
    """Return one 6HW sample, using the contract's origin and the problem's lengths."""
    source, boundary = problem.arrays(expand_scalars=False)
    if any(kind != "dirichlet" for kind in problem.boundary_types):
        raise ValueError("FNO inputs require Dirichlet boundaries")
    spec = input_spec or InputSpec(
        domain=(0, problem.lx, 0, problem.ly),
        conductivity_range=None,
        source_range=None,
        boundary_range=None,
    )
    x0, x1, y0, y1 = spec.domain
    for length, span in ((problem.lx, x1 - x0), (problem.ly, y1 - y0)):
        if not math.isclose(float(length), span, rel_tol=np.finfo(np.float32).eps):
            raise ValueError("Problem lengths must match the InputSpec domain spans")

    shape = (int(problem.ny), int(problem.nx))
    boundary = np.broadcast_to(boundary, shape)
    values = np.zeros((len(CHANNELS), *shape), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        values[0] = problem.k
        values[1] = source
        values[2, [0, -1], :] = boundary[[0, -1], :]
        values[2, :, 0] = boundary[:, 0]
        values[2, :, -1] = boundary[:, -1]
        values[3, [0, -1], :] = 1
        values[3, :, [0, -1]] = 1
    values[4] = np.linspace(x0, x1, problem.nx, dtype=np.float32)
    values[5] = np.linspace(y0, y1, problem.ny, dtype=np.float32)[:, None]
    return spec.validate(values[None])[0]
