"""Validate dataset metadata, sample grids and fixed-temperature labels in batches."""

from __future__ import annotations

import numpy as np

from ..contracts import CHANNELS, InputSpec


def validate_dataset(arrays: dict[str, np.ndarray], metadata: dict) -> None:
    """Check a versioned train/validation pair without loading all mapped data into RAM."""
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("dataset_schema_version")) is not int
        or metadata.get("dataset_schema_version") != 1
    ):
        raise ValueError("Unsupported dataset schema; regenerate or explicitly migrate legacy data")
    spec = InputSpec.from_dict(metadata.get("input_spec"))
    if metadata.get("channels") != list(CHANNELS) or metadata.get("domain") != list(spec.domain):
        raise ValueError("Dataset channel and domain metadata must match its InputSpec")
    split_sizes = metadata.get("split_sizes")
    if not isinstance(split_sizes, dict) or set(split_sizes) != {"train", "val"}:
        raise ValueError("Dataset metadata must declare training and validation split sizes")
    shape = None
    for split in ("train", "val"):
        x, y = arrays.get(f"x_{split}"), arrays.get(f"y_{split}")
        if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
            raise ValueError(f"{split} needs NumPy input and target arrays")
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != 6 or min(x.shape[2:]) < 3:
            raise ValueError(f"x_{split} must be nonempty N6HW")
        if y.shape != (len(x), 1, *x.shape[2:]):
            raise ValueError(f"y_{split} must be N1HW on the same grid")
        if y.dtype.kind not in "fiu":
            raise ValueError(f"y_{split} must contain real numeric temperatures")
        if type(split_sizes[split]) is not int or split_sizes[split] != len(x):
            raise ValueError(f"Dataset split_sizes[{split!r}] disagrees with its arrays")
        if shape is not None and x.shape[2:] != shape:
            raise ValueError("Training and validation grids must match")
        shape = x.shape[2:]
        if "n" in metadata and (
            type(metadata["n"]) is not int or x.shape[2:] != (metadata["n"], metadata["n"])
        ):
            raise ValueError("Dataset n metadata does not match its grid")
        for start in range(0, len(x), 16):
            batch = spec.validate(x[start : start + 16])
            with np.errstate(over="ignore", invalid="ignore"):
                target = np.asarray(y[start : start + 16], dtype=np.float32)
            if not np.isfinite(target).all():
                raise ValueError("Dataset targets must be finite and representable in float32")
            mask = batch[0, 3].astype(bool)
            # Dirichlet labels copy the prescribed values exactly at storage precision.
            if not np.array_equal(target[:, 0][:, mask], batch[:, 2][:, mask]):
                raise ValueError("Target boundary temperatures do not match input boundary values")
