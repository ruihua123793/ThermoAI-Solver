"""Versioned FNO artifacts with complete physical and network contracts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from ..contracts import InputSpec, ModelSpec
from ..dataset import dataset_fingerprint as dataset_fingerprint
from .models import FNO2d
from .runtime import ChannelNormalizer, PhysicalPredictor, resolve_device

CHECKPOINT_SCHEMA_VERSION = 1


def _contract_digest(artifact: dict) -> str:
    contract = {
        key: artifact[key]
        for key in ("schema_version", "model_config", "input_spec", "dataset_sha256", "software")
    }
    statistics = artifact["normalization"]
    if not isinstance(statistics, dict) or set(statistics) != {
        "x_mean",
        "x_std",
        "y_mean",
        "y_std",
    }:
        raise ValueError("Checkpoint must contain the complete normalization configuration")
    normalizer = ChannelNormalizer(**statistics)
    contract["normalization"] = {
        name: tensor.tolist() for name, tensor in normalizer.state_dict().items()
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def save_checkpoint(
    path,
    model,
    normalizer,
    input_spec,
    model_spec,
    *,
    dataset_sha256,
    dataset_metadata,
    seed,
    best_epoch,
    best_loss,
):
    if not isinstance(input_spec, InputSpec) or not isinstance(model_spec, ModelSpec):
        raise ValueError("Checkpoint creation requires explicit InputSpec and ModelSpec contracts")
    if not isinstance(model, FNO2d) or model.model_spec != model_spec:
        raise ValueError("Checkpoint ModelSpec does not match its FNO")
    if (
        type(seed) is not int
        or not 0 <= seed <= 2**32 - 1
        or type(best_epoch) is not int
        or best_epoch < 0
    ):
        raise ValueError("Checkpoint seed and best epoch must be valid nonnegative integers")
    if not np.isfinite(best_loss) or best_loss < 0:
        raise ValueError("Checkpoint validation loss must be finite and nonnegative")
    try:
        software_version = version("thermoai-solver")
    except PackageNotFoundError:
        software_version = "source"
    artifact = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_config": model_spec.to_dict(),
        "input_spec": input_spec.to_dict(),
        "model_state_dict": {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        },
        "normalization": normalizer.state_dict(),
        "dataset_sha256": dataset_sha256,
        "dataset_metadata": dataset_metadata,
        "software": {
            "thermoai": software_version,
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
        },
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_mse_normalized": best_loss,
    }
    artifact["contract_sha256"] = _contract_digest(artifact)
    # Apply the reader's contract checks before replacing an existing artifact.
    # Otherwise an invalid provenance hash can be saved successfully but can
    # never be loaded again by read_checkpoint().
    _validate_checkpoint(artifact)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete artifact, including when interrupted during IO.
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(artifact, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_model_state(state, model_spec):
    # Meta tensors describe the architecture without allocating random CPU/GPU
    # weights or advancing the caller's random-number generators.
    config = model_spec.to_dict()
    config.pop("kind")
    with torch.device("meta"):
        expected = FNO2d(**config).state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Checkpoint weights do not match its FNO parameter set")
    for name, tensor in state.items():
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.shape != expected[name].shape
            or tensor.dtype != expected[name].dtype
            or tensor.layout != torch.strided
            or tensor.is_meta
        ):
            raise ValueError(f"Checkpoint parameter {name!r} has an incompatible shape or dtype")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Checkpoint parameter {name!r} contains nonfinite values")


def _validate_checkpoint(artifact) -> tuple[dict, InputSpec, ModelSpec]:
    if (
        not isinstance(artifact, dict)
        or type(artifact.get("schema_version")) is not int
        or artifact.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
    ):
        raise ValueError(
            "Unsupported checkpoint schema; unversioned legacy weights require explicit offline migration or retraining"
        )
    required = {
        "model_config",
        "input_spec",
        "model_state_dict",
        "normalization",
        "dataset_sha256",
        "software",
        "contract_sha256",
    }
    if not required <= artifact.keys():
        raise ValueError("Checkpoint is missing its physical, model or provenance contract")
    fingerprint = artifact["dataset_sha256"]
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in fingerprint)
    ):
        raise ValueError("Checkpoint has an invalid training-data fingerprint")
    try:
        contract_hash = _contract_digest(artifact)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("Checkpoint contains invalid contract metadata") from exc
    if artifact["contract_sha256"] != contract_hash:
        raise ValueError(
            "Checkpoint contract integrity check failed; model or input metadata has changed"
        )
    input_spec = InputSpec.from_dict(artifact["input_spec"])
    model_spec = ModelSpec.from_dict(artifact["model_config"])
    _validate_model_state(artifact["model_state_dict"], model_spec)
    return artifact, input_spec, model_spec


def _read_checkpoint_snapshot(
    path: str | Path, *, expected_file_sha256: str | None = None
) -> tuple[dict, InputSpec, ModelSpec, str]:
    """Hash and deserialize identical bytes without retaining a whole file in RAM.

    A copied snapshot prevents a path replacement or in-place update between
    hashing and torch.load from changing the model being deserialized.
    """
    hasher = hashlib.sha256()
    with (
        Path(path).open("rb") as source,
        tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b") as snapshot,
    ):
        initial_stat = os.fstat(source.fileno())
        while chunk := source.read(1024 * 1024):
            hasher.update(chunk)
            snapshot.write(chunk)
        final_stat = os.fstat(source.fileno())
        if (initial_stat.st_size, initial_stat.st_mtime_ns, initial_stat.st_ctime_ns) != (
            final_stat.st_size,
            final_stat.st_mtime_ns,
            final_stat.st_ctime_ns,
        ):
            raise ValueError(
                "Checkpoint changed while being read; publish complete files atomically"
            )
        file_sha256 = hasher.hexdigest()
        if expected_file_sha256 is not None and file_sha256 != expected_file_sha256:
            raise ValueError(
                "Checkpoint file changed after session construction; create a new session"
            )
        snapshot.seek(0)
        artifact = torch.load(snapshot, map_location="cpu", weights_only=True)
    artifact, input_spec, model_spec = _validate_checkpoint(artifact)
    return artifact, input_spec, model_spec, file_sha256


def read_checkpoint(path: str | Path) -> tuple[dict, InputSpec, ModelSpec]:
    """Load a validated checkpoint from one immutable byte snapshot."""
    artifact, input_spec, model_spec, _ = _read_checkpoint_snapshot(path)
    return artifact, input_spec, model_spec


def load_predictor(
    path: str | Path, device="cpu", *, expected_file_sha256: str | None = None
) -> PhysicalPredictor:
    artifact, input_spec, model_spec, file_sha256 = _read_checkpoint_snapshot(
        path, expected_file_sha256=expected_file_sha256
    )
    config = model_spec.to_dict()
    config.pop("kind")
    model = FNO2d(**config)
    state = artifact["model_state_dict"]
    try:
        model.load_state_dict(state, strict=True)
    except (TypeError, RuntimeError) as exc:
        raise ValueError("Checkpoint weights do not match its complete ModelSpec") from exc
    normalizer = ChannelNormalizer(**artifact["normalization"])
    predictor = PhysicalPredictor(model, normalizer, input_spec, model_spec)
    predictor.artifact_contract_sha256 = artifact["contract_sha256"]
    predictor.artifact_file_sha256 = file_sha256
    return predictor.to(resolve_device(device)).eval()
