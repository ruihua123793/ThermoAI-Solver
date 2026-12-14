"""Exercise model contracts and orchestration without optimization or training."""

import hashlib
import json
import tempfile
import weakref
from contextlib import nullcontext
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

import numpy as np
import torch

from thermoai import HeatProblem
from thermoai.contracts import InputSpec, ModelSpec
from thermoai.dataset import encode_problem
from thermoai.ml import PredictorSession, training
from thermoai.ml.checkpoint import load_predictor, read_checkpoint, save_checkpoint
from thermoai.ml.ensemble import _ensemble_moments
from thermoai.ml.models import FNO2d, SpectralConv2d
from thermoai.ml.runtime import ChannelNormalizer

torch.set_num_threads(1)
for magnitude in (1e20, 3e38):
    values = [torch.tensor([magnitude]), torch.tensor([-magnitude])]
    mean, std = _ensemble_moments(values)
    assert mean.dtype == std.dtype == torch.float32
    torch.testing.assert_close(mean, torch.zeros_like(mean), rtol=0, atol=0)
    torch.testing.assert_close(std, values[0])
spectral = SpectralConv2d(1, 1, modes=4)
with torch.no_grad():
    spectral.weight_positive.zero_()
    spectral.weight_negative.zero_()
    spectral.weight_negative[0, 0, :, 0] = torch.tensor([1, 2, 3, 4])
for height in (3, 4, 5, 8, 12):
    wave = np.cos(2 * np.pi * np.arange(height) / height).astype(np.float32)
    tensor = torch.from_numpy(np.broadcast_to(wave[:, None], (height, 7)).copy())[None, None]
    with torch.inference_mode():
        torch.testing.assert_close(spectral(tensor), 2 * tensor, atol=2e-6, rtol=2e-6)
legacy = SpectralConv2d(1, 1, modes=4, architecture_version=1)
legacy.load_state_dict(spectral.state_dict())
with torch.inference_mode():
    torch.testing.assert_close(legacy(tensor), spectral(tensor))
try:
    legacy(torch.zeros(1, 1, 3, 7))
except ValueError:
    pass
else:
    raise AssertionError("Ambiguous legacy frequency cropping accepted")
assert ModelSpec().architecture_version == 2

spec = InputSpec()
inputs = np.stack([encode_problem(HeatProblem(nx=7, ny=3))] * 2)
normalizer = ChannelNormalizer(torch.zeros(1, 6, 1, 1), torch.ones(1, 6, 1, 1),
                               torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 1, 1))
model = FNO2d(in_channels=6, width=4, modes=4, depth=1, padding=0)
with tempfile.TemporaryDirectory(prefix="thermoai-ml-") as directory:
    root = Path(directory)
    checkpoint = root / "untrained.pt"
    def save():
        save_checkpoint(checkpoint, model, normalizer, spec, model.model_spec,
                        dataset_sha256="0" * 64, dataset_metadata={}, seed=0,
                        best_epoch=0, best_loss=0.)
    save()
    original_file = checkpoint.read_bytes()
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        load_predictor(checkpoint)
    finally:
        torch.set_default_dtype(previous_dtype)
    # Pause publication after the last batch. A second writer must be rejected
    # before it can create a directory, and close must not race with os.replace.
    with PredictorSession(checkpoint, device="cpu", batch_size=1) as resident:
        entered, release = Event(), Event()
        failures = []
        save_npz = np.savez_compressed

        def stalled_save(*args, **kwargs):
            entered.set()
            if not release.wait(timeout=30):
                raise TimeoutError("Publication latch timed out")
            return save_npz(*args, **kwargs)

        def publish():
            try:
                resident.predict_to_file(inputs, root / "locked.npz")
            except BaseException as exc:
                failures.append(exc)

        with patch("thermoai.ml.inference.np.savez_compressed", side_effect=stalled_save):
            task = Thread(target=publish, daemon=True)
            task.start()
            try:
                assert entered.wait(timeout=30)
                with np.testing.assert_raises_regex(RuntimeError, "already in use"):
                    resident.close()
                with np.testing.assert_raises_regex(RuntimeError, "already in use"):
                    resident.predict(inputs)
                with np.testing.assert_raises_regex(RuntimeError, "already in use"):
                    resident.predict_to_file(inputs, root / "unused" / "locked.npz")
                assert not (root / "unused").exists()
            finally:
                release.set()
                task.join(timeout=30)
        assert not task.is_alive() and not failures, failures
        original = (root / "locked.npz").read_bytes()
        with patch("thermoai.ml.inference.os.replace", side_effect=OSError("Interrupted")):
            with np.testing.assert_raises(OSError):
                resident.predict_to_file(inputs, root / "locked.npz")
        assert (root / "locked.npz").read_bytes() == original
        predictions = resident.iter_predict(inputs)
        next(predictions)
        with np.testing.assert_raises_regex(RuntimeError, "already in use"):
            resident.close()
        predictions.close()
        assert resident.predict(inputs)[0].shape == (2, 1, 3, 7)
    with np.testing.assert_raises_regex(RuntimeError, "closed"):
        resident.predict_to_file(inputs, root / "unused" / "locked.npz")
    assert not (root / "unused").exists()

    model.double()
    try:
        save()
    except ValueError:
        pass
    else:
        raise AssertionError("Un-loadable parameter dtype was published")
    assert checkpoint.read_bytes() == original_file
    model.float()
    contract = read_checkpoint(checkpoint)[0]["contract_sha256"]
    file_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with PredictorSession(checkpoint, device="cpu", batch_size=1,
                          memory_policy="sequential") as session:
        session.predict_to_file(inputs, root / "prediction.npz")
        with np.load(root / "prediction.npz", allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata_json"].item()))
            assert metadata["prediction_schema_version"] == 2
            assert metadata["checkpoint_files_sha256"] == [file_hash]
        predictions = session.iter_predict(inputs)
        next(predictions)
        with torch.no_grad():
            model.project[-1].bias.add_(1)
        save()
        assert read_checkpoint(checkpoint)[0]["contract_sha256"] == contract
        try:
            next(predictions)
        except ValueError as error:
            assert "file changed" in str(error)
        else:
            raise AssertionError("Replaced model weights accepted mid-prediction")
        finally:
            predictions.close()

# Exercise the real orchestration with ordinary weakref objects only.
# The optimizer guard makes accidental model training fail immediately.
references = []


class FakePredictor:
    pass


def fake_member(*args, **kwargs):
    assert not any(reference() is not None for reference in references)
    predictor = FakePredictor()
    references.append(weakref.ref(predictor))
    return predictor, {"member": len(references)}


arrays = {"x_train": inputs, "y_train": np.zeros((2, 1, 3, 7), dtype=np.float32)}
snapshot = (arrays, {"input_spec": spec.to_dict()}, "0" * 64)
with (
    patch.object(training, "train_member", side_effect=fake_member),
    patch.object(training, "open_dataset", return_value=nullcontext(snapshot)),
    patch.object(training, "dataset_fingerprint", return_value="0" * 64),
    patch.object(torch.optim, "Adam", side_effect=AssertionError("Training is forbidden")),
):
    training.train_ensemble("unused", "unused", members=3, threads=1)
assert len(references) == 3 and not any(reference() is not None for reference in references)
