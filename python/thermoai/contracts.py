"""Versioned physical input and neural model contracts shared by all ML stages."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

CHANNELS = ("conductivity_k", "source_Q", "boundary_T", "boundary_mask", "x", "y")


@dataclass(frozen=True)
class InputSpec:
    schema_version: int = 1
    channels: tuple[str, ...] = CHANNELS
    domain: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)
    conductivity_form: str = "constant_per_sample"
    boundary_type: str = "dirichlet"
    coordinate_unit: str = "declared_length_unit"
    temperature_unit: str = "declared_temperature_unit"
    conductivity_unit: str = "declared_conductivity_unit"
    source_unit: str = "declared_source_unit"
    conductivity_range: tuple[float, float] | None = (0.5, 2.0)
    source_range: tuple[float, float] | None = (-20.0, 20.0)
    boundary_range: tuple[float, float] | None = (-1.0, 1.0)

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported InputSpec schema_version")
        object.__setattr__(self, "channels", tuple(self.channels))
        object.__setattr__(self, "domain", tuple(float(v) for v in self.domain))
        if self.channels != CHANNELS:
            raise ValueError("Input channel order must be [k,Q,boundary_T,boundary_mask,x,y]")
        if len(self.domain) != 4 or not all(math.isfinite(v) for v in self.domain):
            raise ValueError("Input domain must contain four finite coordinates")
        x0, x1, y0, y1 = self.domain
        for lower, upper in ((x0, x1), (y0, y1)):
            if upper <= lower or not math.isfinite(upper - lower):
                raise ValueError("Input domain lengths must be finite and positive")
            with np.errstate(over="ignore", invalid="ignore"):
                endpoints = np.asarray((lower, upper), dtype=np.float32)
            if not np.isfinite(endpoints).all() or endpoints[1] <= endpoints[0]:
                raise ValueError("Input domain endpoints must be distinct finite float32 values")
        if self.conductivity_form != "constant_per_sample" or self.boundary_type != "dirichlet":
            raise ValueError(
                "This FNO supports sample-wise constant conductivity and Dirichlet boundaries"
            )
        if not all(
            isinstance(value, str) and value
            for value in (
                self.coordinate_unit,
                self.temperature_unit,
                self.conductivity_unit,
                self.source_unit,
            )
        ):
            raise ValueError("Physical unit declarations must be nonempty")
        for name in ("conductivity_range", "source_range", "boundary_range"):
            value = getattr(self, name)
            if value is not None:
                value = tuple(float(v) for v in value)
                if (
                    len(value) != 2
                    or not all(math.isfinite(v) for v in value)
                    or value[1] < value[0]
                ):
                    raise ValueError(f"Invalid {name}")
                if name == "conductivity_range" and value[0] <= 0:
                    raise ValueError("Conductivity bounds must be positive")
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    endpoints = np.asarray(value, dtype=np.float32)
                if not np.isfinite(endpoints).all() or any(
                    original != 0 and rounded == 0 for original, rounded in zip(value, endpoints)
                ):
                    raise ValueError(f"{name} endpoints overflow or underflow float32")
                object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "InputSpec":
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("InputSpec must contain its complete versioned field set")
        return cls(**data)

    def validate(self, values: np.ndarray, *, allow_extrapolation: bool = False) -> np.ndarray:
        """Check physical structure always; range overrides must be explicit."""
        if not isinstance(allow_extrapolation, bool):
            raise ValueError("allow_extrapolation must be a boolean")
        raw = np.asarray(values)
        if raw.dtype.kind not in "fiu":
            raise ValueError("Thermal inputs must contain real numeric values")
        with np.errstate(over="ignore", invalid="ignore"):
            x = np.asarray(raw, dtype=np.float32)
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != 6 or min(x.shape[2:]) < 3:
            raise ValueError(
                "Thermal inputs must be nonempty N6HW with at least three nodes per axis"
            )
        if not np.isfinite(x).all():
            raise ValueError("Thermal inputs contain nonfinite values")
        k = x[:, 0]
        if (k <= 0).any() or not np.array_equal(k, np.broadcast_to(k[:, :1, :1], k.shape)):
            raise ValueError("Conductivity must be positive and constant within each sample")
        height, width = x.shape[2:]
        mask = np.zeros((height, width), dtype=np.float32)
        mask[[0, -1], :] = 1
        mask[:, [0, -1]] = 1
        if not np.array_equal(x[:, 3], np.broadcast_to(mask, x[:, 3].shape)):
            raise ValueError("Boundary mask must mark exactly the four grid edges")
        if not np.all(x[:, 2, 1:-1, 1:-1] == 0):
            raise ValueError("Boundary-temperature values must be zero at interior nodes")
        x0, x1, y0, y1 = self.domain
        for channel, lower, upper, count in (
            (4, x0, x1, width),
            (5, y0, y1, height),
        ):
            axis = np.linspace(lower, upper, count, dtype=np.float32).astype(np.float64)
            if not np.all(np.diff(axis) > 0):
                raise ValueError("Regular-grid coordinates must remain distinct in float32")
            expected = axis[None, :] if channel == 4 else axis[:, None]
            # Scale tolerance by the physical span, not the coordinate offset.
            # A fixed atol accepts zero coordinates on tiny domains; relative
            # tolerance against absolute coordinates hides errors far from zero.
            coordinates = x[:, channel].astype(np.float64)
            if not np.all(np.diff(coordinates, axis=2 if channel == 4 else 1) > 0):
                raise ValueError(
                    "Input grid coordinates must be strictly increasing along each axis"
                )
            error = np.abs(coordinates - expected)
            if not np.all(error <= 1e-5 * (upper - lower)):
                raise ValueError(
                    "Coordinate channels do not match the model domain and regular grid"
                )
        if not allow_extrapolation:
            for name, values in (
                ("conductivity_range", k),
                ("source_range", x[:, 1]),
                ("boundary_range", x[:, 2][:, mask.astype(bool)]),
            ):
                bounds = getattr(self, name)
                if bounds is None:
                    continue
                # Inputs and endpoints share the model's precision. Rounding each
                # endpoint allows its own conversion error even at very small scales.
                lower, upper = np.asarray(bounds, dtype=np.float32)
                if np.min(values) < lower or np.max(values) > upper:
                    raise ValueError(
                        f"Input exceeds model {name}={bounds}; enable allow_extrapolation explicitly to override numeric ranges"
                    )
        return np.ascontiguousarray(x)


@dataclass(frozen=True)
class ModelSpec:
    kind: str = "fno"
    architecture_version: int = 2
    in_channels: int = 6
    width: int = 16
    modes: int = 8
    depth: int = 4
    padding: int = 6

    def __post_init__(self):
        if self.kind != "fno" or self.in_channels != 6:
            raise ValueError("ModelSpec must describe a six-channel FNO")
        if type(self.architecture_version) is not int or self.architecture_version not in (1, 2):
            raise ValueError("Unsupported FNO architecture version")
        for name in ("in_channels", "width", "modes", "depth", "padding"):
            value = getattr(self, name)
            minimum = 0 if name == "padding" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"Invalid model {name}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError(
                "ModelSpec must include the complete architecture version and network configuration"
            )
        return cls(**data)
