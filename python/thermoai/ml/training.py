"""FNO training against versioned, memory-map-compatible thermal datasets."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..contracts import InputSpec, ModelSpec
from ..dataset import _close_maps, dataset_fingerprint, load_dataset_snapshot
from ..dataset import load_dataset as load_dataset
from .checkpoint import save_checkpoint
from .models import FNO2d
from .runtime import ChannelNormalizer, PhysicalPredictor, resolve_device


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


class _NormalizedSamples(Dataset):
    def __init__(self, x, y, normalization):
        self.x, self.y = x, y
        self.stats = normalization.state_dict()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        # Copy only one sample, including when the backing NPY map is read-only.
        x = torch.from_numpy(np.array(self.x[index], dtype=np.float32, copy=True))
        y = torch.from_numpy(np.array(self.y[index], dtype=np.float32, copy=True))
        return (
            (x - self.stats["x_mean"][0]) / self.stats["x_std"][0],
            (y - self.stats["y_mean"][0]) / self.stats["y_std"][0],
        )


def _require_dataset_unchanged(data_path, expected_sha256):
    if data_path is not None and dataset_fingerprint(data_path) != expected_sha256:
        raise ValueError(
            "Dataset changed after loading; keep source data immutable during training"
        )


def train_member(
    arrays,
    normalizer,
    output,
    *,
    input_spec,
    model_spec,
    dataset_sha256,
    dataset_metadata,
    seed,
    epochs,
    batch_size,
    device,
    patience=15,
    learning_rate=0.002,
    data_path=None,
):
    seed_everything(seed)
    config = model_spec.to_dict()
    config.pop("kind")
    model = FNO2d(**config).to(device)
    train_loader = DataLoader(
        _NormalizedSamples(arrays["x_train"], arrays["y_train"], normalizer),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        _NormalizedSamples(arrays["x_val"], arrays["y_val"], normalizer),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x.to(device)), y.to(device))
            if not torch.isfinite(loss):
                raise ArithmeticError("Training loss became nonfinite")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_total = sum(
                criterion(model(x.to(device)), y.to(device)).item() * len(x) for x, y in val_loader
            )
        val_loss = val_total / len(arrays["x_val"])
        if not np.isfinite(val_loss):
            raise ArithmeticError("Validation loss became nonfinite")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"fno seed={seed} epoch={epoch}/{epochs} val_mse={val_loss:.6g}", flush=True)
        if epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    output = Path(output)
    name = f"fno_seed{seed}.pt"
    _require_dataset_unchanged(data_path, dataset_sha256)
    save_checkpoint(
        output / name,
        model,
        normalizer,
        input_spec,
        model_spec,
        dataset_sha256=dataset_sha256,
        dataset_metadata=dataset_metadata,
        seed=seed,
        best_epoch=best_epoch,
        best_loss=best_loss,
    )
    return PhysicalPredictor(model, normalizer, input_spec, model_spec).to(device).eval(), {
        "checkpoint": name,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "best_val_mse_normalized": best_loss,
    }


def train_ensemble(
    data_path: str | Path,
    output: str | Path,
    *,
    members=3,
    epochs=40,
    batch_size=16,
    width=16,
    modes=8,
    depth=4,
    padding=6,
    device="auto",
    threads=4,
    seed=1729,
    patience=15,
    learning_rate=0.002,
):
    if any(
        isinstance(v, bool) or not isinstance(v, int) or v < 1
        for v in (members, epochs, batch_size, width, modes, depth, threads, patience)
    ):
        raise ValueError("Training dimensions and counts must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**32 - 1 - 101 * (members - 1)
    ):
        raise ValueError("Member seeds must fit in uint32")
    model_spec = ModelSpec(width=width, modes=modes, depth=depth, padding=padding)
    torch.set_num_threads(threads)
    selected_device = resolve_device(device)
    data_path = Path(data_path).resolve()
    arrays, metadata, fingerprint = load_dataset_snapshot(data_path)
    try:
        spec = InputSpec.from_dict(metadata["input_spec"])
        normalizer = ChannelNormalizer.fit(
            arrays["x_train"], arrays["y_train"], batch_size=batch_size
        )
        trained = []
        for index in range(members):
            _require_dataset_unchanged(data_path, fingerprint)
            predictor, info = train_member(
                arrays,
                normalizer,
                output,
                input_spec=spec,
                model_spec=model_spec,
                dataset_sha256=fingerprint,
                dataset_metadata=metadata,
                seed=seed + 101 * index,
                epochs=epochs,
                batch_size=batch_size,
                device=selected_device,
                patience=patience,
                learning_rate=learning_rate,
                data_path=data_path,
            )
            # Assignment to '_' would retain this device model while the next
            # train_member call runs. The ensemble keeps metadata, not predictors.
            del predictor
            trained.append(info)
    except BaseException:
        _close_maps(arrays, flush=False, suppress_errors=True)
        raise
    _close_maps(arrays, flush=False)
    return trained
