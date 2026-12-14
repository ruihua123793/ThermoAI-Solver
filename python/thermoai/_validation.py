"""Shared validation before converting physical values to floating point."""

from __future__ import annotations

import numpy as np


def boolean(value, *, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def real_scalar(value, *, name: str) -> float:
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a finite real scalar")
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(raw)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real scalar")
    return result


def solver_settings(atol, rtol, max_iterations, check_every) -> tuple[float, float, int, int]:
    atol = real_scalar(atol, name="atol")
    rtol = real_scalar(rtol, name="rtol")
    if atol < 0 or rtol < 0 or (atol == 0 and rtol == 0):
        raise ValueError("atol/rtol must be nonnegative and not both zero")
    counts = []
    maximum_count = int(np.iinfo(np.uintp).max)
    for name, value in (("max_iterations", max_iterations), ("check_every", check_every)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or not 1 <= value <= maximum_count
        ):
            raise ValueError(f"{name} must be an integer in [1, {maximum_count}]")
        counts.append(int(value))
    return atol, rtol, counts[0], counts[1]


def real_array(values, *, name: str, copy: bool = False) -> np.ndarray:
    """Reject non-real or nonfinite data and return contiguous float64 values."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values")
    with np.errstate(over="ignore", invalid="ignore"):
        result = (
            np.array(raw, dtype=np.float64, order="C", copy=True)
            if copy
            else np.asarray(raw, dtype=np.float64, order="C")
        )
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite float64 values")
    return result
