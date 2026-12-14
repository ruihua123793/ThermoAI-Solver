"""Generate deterministic training and validation samples with the CPU solver."""

from __future__ import annotations

import numpy as np

from ..contracts import CHANNELS, InputSpec
from ..solver import HeatProblem, solve
from .encoding import encode_problem
from .storage import dataset_writer


def generate_dataset(path, *, n=33, train=512, val=128, seed=1729, storage=None) -> dict:
    for name, value, minimum in (("n", n, 5), ("train", train, 1), ("val", val, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n, train, val, seed = map(int, (n, train, val, seed))
    spec = InputSpec()
    metadata = {
        "dataset_schema_version": 1,
        "input_spec": spec.to_dict(),
        "seed": seed,
        "n": n,
        "channels": list(CHANNELS),
        "split_sizes": {"train": train, "val": val},
        "equation": "-k*Laplacian(T)=Q",
        "domain": list(spec.domain),
        "label_solver": "C++ CG, float64; storage float32",
        "boundary_order": "left,right,bottom,top; bottom/top own corners",
        "distribution": {
            "conductivity": [0.5, 2.0],
            "source_amplitude": [-20, 20],
            "source_center": [0.2, 0.8],
            "source_width": [0.08, 0.25],
            "boundary_temperature": [-1, 1],
        },
    }
    with dataset_writer(path, metadata, storage) as arrays:
        xx, yy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        streams = np.random.SeedSequence(seed).spawn(2)
        for (split, count), stream in zip(metadata["split_sizes"].items(), streams, strict=True):
            rng = np.random.default_rng(stream)
            for index in range(count):
                k = rng.uniform(0.5, 2.0)
                amplitude = rng.uniform(-20, 20)
                cx, cy = rng.uniform(0.2, 0.8, size=2)
                width = rng.uniform(0.08, 0.25)
                left, right, bottom, top = rng.uniform(-1, 1, size=4)
                source = amplitude * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * width**2))
                boundary = np.zeros((n, n))
                boundary[:, 0], boundary[:, -1] = left, right
                boundary[0, :], boundary[-1, :] = bottom, top
                problem = HeatProblem(n, n, k=k, source=source, boundary=boundary)
                result = solve(problem, method="cg", backend="cpu", atol=1e-8)
                arrays[f"x_{split}"][index] = encode_problem(problem, input_spec=spec)
                arrays[f"y_{split}"][index] = result.temperature[None]
    return metadata
