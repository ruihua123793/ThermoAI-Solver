"""FNO runtime with lazily imported training entry points."""

from ..contracts import InputSpec, ModelSpec
from ..dataset import load_dataset
from .checkpoint import load_predictor
from .ensemble import EnsemblePredictor
from .inference import PredictorSession, predict, predict_checkpoints
from .models import FNO2d, SpectralConv2d
from .runtime import ChannelNormalizer, PhysicalPredictor

__all__ = [
    "FNO2d",
    "SpectralConv2d",
    "ChannelNormalizer",
    "PhysicalPredictor",
    "EnsemblePredictor",
    "load_dataset",
    "load_predictor",
    "train_ensemble",
    "predict",
    "predict_checkpoints",
    "PredictorSession",
    "InputSpec",
    "ModelSpec",
]


def __getattr__(name):
    if name == "train_ensemble":
        from .training import train_ensemble

        return train_ensemble
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
