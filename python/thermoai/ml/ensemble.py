"""Online ensemble moments without stacking every member prediction."""

from __future__ import annotations

import torch
from torch import nn

from .runtime import PhysicalPredictor


def _ensemble_moments(predictions):
    """Accumulate float32 temperature moments without float32 square overflow."""
    mean, m2, output_dtype = None, None, None
    count = 0
    for count, prediction in enumerate(predictions, 1):
        if not isinstance(prediction, torch.Tensor) or not prediction.is_floating_point():
            raise ValueError("Ensemble predictions must be real floating-point tensors")
        if output_dtype is None:
            output_dtype = prediction.dtype
        value = prediction.to(torch.float64)
        if mean is None:
            mean, m2 = value, torch.zeros_like(value)
        else:
            if value.shape != mean.shape:
                raise ValueError("Ensemble predictions must have identical shapes")
            delta = value - mean
            mean = mean + delta / count
            m2 = m2 + delta * (value - mean)
    if mean is None:
        raise ValueError("An ensemble needs at least one prediction")
    result = mean.to(output_dtype)
    std = (m2 / count).clamp_min(0).sqrt().to(output_dtype)
    if not torch.isfinite(result).all() or not torch.isfinite(std).all():
        raise ArithmeticError("Ensemble moments contain nonfinite values")
    return result, std


class EnsemblePredictor(nn.Module):
    def __init__(self, members: list[PhysicalPredictor]):
        super().__init__()
        if not members:
            raise ValueError("An ensemble needs at least one member")
        self.input_spec = members[0].input_spec
        if any(member.input_spec.to_dict() != self.input_spec.to_dict() for member in members):
            raise ValueError("Ensemble members declare incompatible InputSpecs")
        self.members = nn.ModuleList(members)

    def forward(self, x):
        return self.mean_and_std(x)[0]

    def mean_and_std(self, x):
        return _ensemble_moments(member(x) for member in self.members)
