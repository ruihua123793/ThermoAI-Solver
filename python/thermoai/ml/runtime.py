"""Shared inference runtime; independent of optimizers and training orchestration."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..contracts import InputSpec, ModelSpec
from .models import FNO2d


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    name = str(name)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("The device must be cpu, auto or cuda")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but this PyTorch installation has no usable CUDA device")
    return device


class ChannelNormalizer:
    def __init__(self, x_mean, x_std, y_mean, y_std):
        for mean, std, channels in ((x_mean, x_std, 6), (y_mean, y_std, 1)):
            if not all(
                isinstance(value, torch.Tensor) and value.is_floating_point()
                for value in (mean, std)
            ):
                raise ValueError("Normalization statistics must be real floating-point tensors")
            if mean.shape != (1, channels, 1, 1) or std.shape != mean.shape:
                raise ValueError("Normalization statistics have incorrect channel shapes")
            if (
                not torch.isfinite(mean).all()
                or not torch.isfinite(std).all()
                or not (std > 0).all()
            ):
                raise ValueError("Normalization statistics must be finite with positive scales")
        for name, value in zip(
            ("x_mean", "x_std", "y_mean", "y_std"), (x_mean, x_std, y_mean, y_std)
        ):
            copied = value.detach().cpu().to(torch.float32).clone()
            if not torch.isfinite(copied).all() or (
                name.endswith("std") and not (copied > 0).all()
            ):
                raise ValueError("Normalization statistics must be representable in float32")
            setattr(self, name, copied)

    @classmethod
    def fit(cls, x_train: np.ndarray, y_train: np.ndarray, *, batch_size: int = 16):
        """Accumulate training-only moments without copying the full dataset."""

        def statistics(array):
            mean = np.zeros(array.shape[1], dtype=np.float64)
            m2 = np.zeros_like(mean)
            count = 0
            for start in range(0, len(array), batch_size):
                batch = np.asarray(array[start : start + batch_size], dtype=np.float64)
                if not np.isfinite(batch).all():
                    raise ValueError("Normalization data contain nonfinite values")
                batch_count = batch.shape[0] * batch.shape[2] * batch.shape[3]
                batch_mean = batch.mean(axis=(0, 2, 3))
                batch_m2 = batch.var(axis=(0, 2, 3)) * batch_count
                delta = batch_mean - mean
                new_count = count + batch_count
                m2 += batch_m2 + delta**2 * (count * batch_count / new_count)
                mean += delta * (batch_count / new_count)
                count = new_count
            std = np.sqrt(np.maximum(m2 / count, 0)).clip(1e-6)
            return (torch.tensor(v, dtype=torch.float32).reshape(1, -1, 1, 1) for v in (mean, std))

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        for array, channels in ((x_train, 6), (y_train, 1)):
            if (
                not isinstance(array, np.ndarray)
                or array.ndim != 4
                or array.shape[0] < 1
                or array.shape[1] != channels
                or min(array.shape[2:]) < 1
            ):
                raise ValueError("Normalization data must be nonempty N6HW inputs and N1HW targets")
            if array.dtype.kind not in "fiu":
                raise ValueError("Normalization data must contain real numbers")
        if len(x_train) != len(y_train) or x_train.shape[2:] != y_train.shape[2:]:
            raise ValueError(
                "Normalization inputs and targets must share sample and grid dimensions"
            )
        xm, xs = statistics(x_train)
        ym, ys = statistics(y_train)
        return cls(xm, xs, ym, ys)

    def state_dict(self):
        return {
            name: getattr(self, name).detach().cpu()
            for name in ("x_mean", "x_std", "y_mean", "y_std")
        }


class PhysicalPredictor(nn.Module):
    def __init__(
        self,
        model: FNO2d,
        normalizer: ChannelNormalizer,
        input_spec: InputSpec | None = None,
        model_spec: ModelSpec | None = None,
    ):
        super().__init__()
        self.model = model
        self.input_spec = input_spec or InputSpec()
        self.model_spec = model_spec or model.model_spec
        if self.model_spec != model.model_spec:
            raise ValueError("PhysicalPredictor ModelSpec does not match its FNO")
        for name, tensor in normalizer.state_dict().items():
            self.register_buffer(name, tensor.clone())

    def forward(self, x):
        return self.model((x - self.x_mean) / self.x_std) * self.y_std + self.y_mean
