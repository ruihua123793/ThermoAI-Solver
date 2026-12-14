"""Small-unit contracts, translated domains and mapped dataset ownership."""

import json
import tempfile
from pathlib import Path

import numpy as np

from thermoai import HeatProblem
from thermoai.contracts import CHANNELS, InputSpec
from thermoai.dataset import (
    dataset_fingerprint,
    encode_problem,
    generate_dataset,
    open_dataset,
    validate_dataset,
)

spec = InputSpec(
    domain=(10, 11, 20, 21),
    conductivity_range=(1e-9, 2e-9),
    source_range=(-1e-10, 1e-10),
    boundary_range=(-1e-10, 1e-10),
)
problem = HeatProblem(nx=3, ny=3, k=2e-9, source=-1e-10, boundary=1e-10)
x = encode_problem(problem, input_spec=spec)[None]
np.testing.assert_array_equal(x[0, 4, 1], [10, 10.5, 11])
np.testing.assert_array_equal(x[0, 5, :, 1], [20, 20.5, 21])
with np.testing.assert_raises_regex(ValueError, "domain spans"):
    encode_problem(problem, input_spec=InputSpec(domain=(0, 2, 0, 1), conductivity_range=None))
for channel in range(3):
    bad = x.copy()
    if channel == 2:
        bad[0, channel, 0, 0] = 1e-6
    else:
        bad[0, channel] = 1e-6
    with np.testing.assert_raises(ValueError):
        spec.validate(bad)
    spec.validate(bad, allow_extrapolation=True)
with np.testing.assert_raises(ValueError):
    InputSpec(source_range=(0, 1e-90))
zero = InputSpec(domain=spec.domain, conductivity_range=None, source_range=(0, 0))
near_zero = x.copy()
near_zero[:, 1] = np.nextafter(np.float32(0), np.float32(1))
with np.testing.assert_raises(ValueError):
    zero.validate(near_zero)

metadata = {
    "dataset_schema_version": 1,
    "input_spec": spec.to_dict(),
    "domain": list(spec.domain),
    "channels": list(CHANNELS),
    "split_sizes": {"train": 1, "val": 1},
}
y = np.full((1, 1, 3, 3), 1e-10, dtype=np.float64)
arrays = {"x_train": x, "x_val": x, "y_train": y, "y_val": y.copy()}
validate_dataset(arrays, metadata)
arrays["y_val"][0, 0, 0, 0] = 8e-7
with np.testing.assert_raises(ValueError):
    validate_dataset(arrays, metadata)

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    for path in (root / "dataset.npz", root / "mapped"):
        generate_dataset(path, n=5, train=1, val=1)
        with open_dataset(path) as (fields, info, fingerprint):
            assert fingerprint == dataset_fingerprint(path)
            assert fields["x_train"].shape == (1, 6, 5, 5)
            assert info["split_sizes"] == {"train": 1, "val": 1}
            if path.is_dir():
                maps = [value._mmap for value in fields.values()]
        if path.is_dir():
            assert all(mapping.closed for mapping in maps)
            with np.testing.assert_raises(RuntimeError):
                with open_dataset(path) as (fields, _, _):
                    maps = [value._mmap for value in fields.values()]
                    fields.clear()
                    raise RuntimeError("Interrupted reader")
            assert all(mapping.closed for mapping in maps)
            assert json.loads((path / "metadata.json").read_text())["n"] == 5
