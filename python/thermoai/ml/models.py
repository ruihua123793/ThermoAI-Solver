"""Two-dimensional Fourier neural operator for temperature fields."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..contracts import ModelSpec


class SpectralConv2d(nn.Module):
    """Learn low Fourier modes in both signs of the first spatial frequency.

    rfft2 keeps both signs along H and only nonnegative frequencies along W.
    Limiting retained H modes to floor(H/2) prevents the two slices overlapping.
    """

    def __init__(
        self, in_channels: int, out_channels: int, modes: int = 8, *, architecture_version: int = 2
    ):
        super().__init__()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (in_channels, out_channels, modes)
        ):
            raise ValueError("Spectral dimensions and modes must be positive integers")
        if type(architecture_version) is not int or architecture_version not in (1, 2):
            raise ValueError("Unsupported spectral architecture version")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.architecture_version = architecture_version
        scale = 1.0 / (in_channels * out_channels) ** 0.5
        shape = (in_channels, out_channels, modes, modes)
        self.weight_positive = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.weight_negative = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError("Spectral input must be NCHW with matching channels")
        height, width = x.shape[-2:]
        if height < 2 or width < 2:
            raise ValueError("Spectral input requires at least two nodes per axis")
        spectrum = torch.fft.rfft2(x, norm="ortho")
        mh = min(self.modes, height // 2)
        mw = min(self.modes, width // 2 + 1)
        if self.architecture_version == 1 and mh < self.modes:
            raise ValueError(
                "FNO architecture version 1 cannot safely crop negative-frequency weights; "
                "use a grid with padded height >= 2*modes or explicitly migrate the checkpoint"
            )
        out = spectrum.new_zeros((x.shape[0], self.out_channels, height, width // 2 + 1))
        out[:, :, :mh, :mw] = torch.einsum(
            "bihw,iohw->bohw",
            spectrum[:, :, :mh, :mw],
            self.weight_positive[:, :, :mh, :mw],
        )
        out[:, :, -mh:, :mw] = torch.einsum(
            "bihw,iohw->bohw",
            spectrum[:, :, -mh:, :mw],
            # Stored rows represent [-modes, ..., -1]. Keep the rows nearest
            # zero when a smaller grid retains fewer negative frequencies.
            self.weight_negative[:, :, -mh:, :mw],
        )
        return torch.fft.irfft2(out, s=(height, width), norm="ortho")


class FNO2d(nn.Module):
    """Lift, configurable spectral/local blocks, project; pad nonperiodic edges."""

    def __init__(
        self,
        in_channels: int,
        width: int = 16,
        modes: int = 8,
        depth: int = 4,
        padding: int = 6,
        architecture_version: int = 2,
    ):
        super().__init__()
        self.model_spec = ModelSpec(
            in_channels=in_channels,
            width=width,
            modes=modes,
            depth=depth,
            padding=padding,
            architecture_version=architecture_version,
        )
        self.padding = padding
        # The versioned artifact contract uses float32 real parameters and
        # complex64 spectral parameters, independently of process defaults.
        self.lift = nn.Conv2d(in_channels, width, 1, dtype=torch.float32)
        self.spectral = nn.ModuleList(
            [
                SpectralConv2d(width, width, modes, architecture_version=architecture_version)
                for _ in range(depth)
            ]
        )
        self.local = nn.ModuleList(
            [nn.Conv2d(width, width, 1, dtype=torch.float32) for _ in range(depth)]
        )
        self.project = nn.Sequential(
            nn.Conv2d(width, 2 * width, 1, dtype=torch.float32),
            nn.GELU(),
            nn.Conv2d(2 * width, 1, 1, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.model_spec.in_channels:
            raise ValueError("FNO input must be N6HW")
        if min(x.shape[-2:]) < 3:
            raise ValueError("FNO input requires at least three nodes per spatial axis")
        height, width = x.shape[-2:]
        x = self.lift(x)
        if self.padding:
            x = F.pad(x, (0, self.padding, 0, self.padding))
        for spectral, local in zip(self.spectral, self.local):
            x = F.gelu(spectral(x) + local(x))
        return self.project(x[..., :height, :width])
