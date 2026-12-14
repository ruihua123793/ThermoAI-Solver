"""Reusable, physically validated and bounded-memory FNO inference."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..contracts import InputSpec
from .checkpoint import _read_checkpoint_snapshot, load_predictor
from .ensemble import EnsemblePredictor, _ensemble_moments
from .runtime import resolve_device


def _shape(x):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 4
        or x.shape[0] < 1
        or x.shape[1] != 6
        or min(x.shape[2:]) < 3
    ):
        raise ValueError("Prediction input must be a nonempty N6HW NumPy array")
    return x.shape


def _batch_size(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("batch_size must be a positive integer")
    return value


def validate_inputs(x, *, input_spec=None, allow_extrapolation=False):
    return (input_spec or InputSpec()).validate(x, allow_extrapolation=allow_extrapolation)


def _validate_prediction(value, input_shape):
    expected = (input_shape[0], 1, input_shape[2], input_shape[3])
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or tuple(value.shape) != expected
    ):
        raise ValueError(
            "Prediction output must be a real floating-point N1HW tensor on the input grid"
        )
    if not torch.isfinite(value).all():
        raise ArithmeticError("Prediction contains nonfinite values")
    return value


@contextmanager
def _output_map(path, shape):
    """Close every allocated map and finish its writes before publishing output."""
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    try:
        yield array
    except BaseException:
        # A failed prediction is discarded. Preserve its original exception,
        # while releasing the map before TemporaryDirectory removes the files.
        try:
            array._mmap.close()
        except Exception:
            pass
        raise
    else:
        try:
            array.flush()
        finally:
            array._mmap.close()


@torch.inference_mode()
def predict(
    model: nn.Module, x: np.ndarray, device="cpu", batch_size=16, *, allow_extrapolation=False
):
    _shape(x)
    batch_size = _batch_size(batch_size)
    selected_device = resolve_device(device)
    model = model.to(selected_device).eval()
    spec = getattr(model, "input_spec", None)
    if spec is None and isinstance(model, EnsemblePredictor):
        spec = model.members[0].input_spec
    if spec is None:
        raise ValueError("Prediction models must declare an InputSpec")
    result = []
    for start in range(0, len(x), batch_size):
        batch = spec.validate(
            x[start : start + batch_size], allow_extrapolation=allow_extrapolation
        )
        if not batch.flags.writeable:
            batch = batch.copy()
        value = (
            _validate_prediction(model(torch.as_tensor(batch, device=selected_device)), batch.shape)
            .cpu()
            .numpy()
        )
        result.append(value)
    return np.concatenate(result)


class PredictorSession:
    """Load resident members once, or trade IO for one-member device residency.

    Numeric range overrides do not disable checks on coordinates, masks,
    conductivity form or channel meaning. Concurrent use of one session is rejected.
    Iterators retain exclusive use until exhausted or explicitly closed.
    """

    def __init__(
        self,
        checkpoints,
        *,
        device="auto",
        batch_size=16,
        memory_policy="resident",
        allow_extrapolation=False,
    ):
        if isinstance(checkpoints, (str, Path)):
            checkpoints = (checkpoints,)
        self._checkpoints = tuple(Path(p).resolve() for p in checkpoints)
        if not self.checkpoints:
            raise ValueError("At least one checkpoint is required")
        if memory_policy not in {"resident", "sequential"}:
            raise ValueError("memory_policy must be resident or sequential")
        if not isinstance(allow_extrapolation, bool):
            raise ValueError("allow_extrapolation must be a boolean")
        self._device = resolve_device(device)
        self._batch_size = _batch_size(batch_size)
        self._memory_policy = memory_policy
        self._allow_extrapolation = allow_extrapolation
        self._members = []
        self._closed = False
        self._lock = threading.Lock()
        self._input_spec = None
        self._contract_hashes = []
        self._file_hashes = []
        try:
            for path in self.checkpoints:
                if memory_policy == "resident":
                    member = load_predictor(path, self.device)
                    spec = member.input_spec
                    contract_hash = member.artifact_contract_sha256
                    file_hash = member.artifact_file_sha256
                    self._members.append(member)
                    # Keep the list as the only owner in this constructor's
                    # frame, including when a later member fails to load.
                    del member
                else:
                    artifact, spec, _, file_hash = _read_checkpoint_snapshot(path)
                    contract_hash = artifact["contract_sha256"]
                    del artifact
                self._contract_hashes.append(contract_hash)
                self._file_hashes.append(file_hash)
                if self.input_spec is None:
                    self._input_spec = spec
                elif self.input_spec.to_dict() != spec.to_dict():
                    raise ValueError("Ensemble members declare incompatible InputSpecs")
        except BaseException:
            self._members.clear()
            self._closed = True
            raise

    @property
    def checkpoints(self) -> tuple[Path, ...]:
        return self._checkpoints

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def memory_policy(self) -> str:
        return self._memory_policy

    @property
    def allow_extrapolation(self) -> bool:
        return self._allow_extrapolation

    @property
    def input_spec(self) -> InputSpec:
        return self._input_spec

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(
                "PredictorSession is already in use; exhaust or close its active iterator"
            )
        try:
            yield
        finally:
            self._lock.release()

    @contextmanager
    def _prediction(self, x):
        """Keep the entire public operation exclusive, including output publication."""
        with self._exclusive():
            if self._closed:
                raise RuntimeError("PredictorSession is closed")
            _shape(x)
            with closing(self._batches(x)) as batches:
                yield batches

    def _batches(self, x):
        for start in range(0, len(x), self.batch_size):
            batch = self.input_spec.validate(
                x[start : start + self.batch_size], allow_extrapolation=self.allow_extrapolation
            )
            if not batch.flags.writeable:
                batch = batch.copy()
            with torch.inference_mode():
                tensor = torch.as_tensor(batch, device=self.device)

                def predictions():
                    for index, path in enumerate(self.checkpoints):
                        member = (
                            self._members[index]
                            if self.memory_policy == "resident"
                            else load_predictor(
                                path, self.device, expected_file_sha256=self._file_hashes[index]
                            )
                        )
                        if member.artifact_contract_sha256 != self._contract_hashes[index]:
                            raise ValueError(
                                "Checkpoint contract changed after session construction; create a new session"
                            )
                        value = _validate_prediction(member(tensor), batch.shape)
                        if self.memory_policy == "sequential":
                            del member
                        yield value

                with closing(predictions()) as values:
                    mean, spread = _ensemble_moments(values)
                result = mean.cpu().numpy()
                std = spread.cpu().numpy()
            if not np.isfinite(result).all() or not np.isfinite(std).all():
                raise ArithmeticError("Ensemble prediction contains nonfinite values")
            yield result, std

    def iter_predict(self, x):
        """Hold the session from first iteration through exhaustion or close."""
        with self._prediction(x) as batches:
            yield from batches

    def predict(self, x):
        with self._prediction(x) as batches:
            chunks = list(batches)
            return tuple(np.concatenate([item[index] for item in chunks]) for index in (0, 1))

    def predict_to_file(self, x, path):
        """Write compressed output through temporary maps, bounded by batch size."""
        with self._prediction(x) as batches:
            return self._write_predictions(batches, x.shape, Path(path))

    def _write_predictions(self, batches, shape, path):
        if path.suffix.lower() != ".npz":
            raise ValueError("Prediction output must have the .npz extension")
        if path.resolve() in self.checkpoints:
            raise ValueError("Prediction output must not replace a checkpoint used by this session")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="thermoai-predict-", dir=path.parent) as directory:
            work = Path(directory)
            output = work / "prediction.npz"
            with ExitStack() as maps:
                arrays = [
                    maps.enter_context(_output_map(work / name, (shape[0], 1, shape[2], shape[3])))
                    for name in ("temperature.npy", "std.npy")
                ]
                start = 0
                for mean, std in batches:
                    stop = start + len(mean)
                    arrays[0][start:stop], arrays[1][start:stop] = mean, std
                    start = stop
                metadata = {
                    "prediction_schema_version": 2,
                    "input_spec": self.input_spec.to_dict(),
                    "checkpoint_contracts": self._contract_hashes,
                    "checkpoint_files_sha256": self._file_hashes,
                    "uncertainty": "uncalibrated population standard deviation across ensemble members",
                }
                np.savez_compressed(
                    output,
                    temperature=arrays[0],
                    std=arrays[1],
                    metadata_json=np.array(json.dumps(metadata)),
                )
            os.replace(output, path)
        return path

    def close(self):
        """Release resident members only when no operation is in progress."""
        with self._exclusive():
            self._members.clear()
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("PredictorSession is closed")
        return self

    def __exit__(self, *_):
        self.close()


def predict_checkpoints(
    checkpoints,
    x,
    *,
    device="auto",
    batch_size=16,
    memory_policy="resident",
    allow_extrapolation=False,
):
    with PredictorSession(
        checkpoints,
        device=device,
        batch_size=batch_size,
        memory_policy=memory_policy,
        allow_extrapolation=allow_extrapolation,
    ) as session:
        return session.predict(x)
