"""Read versioned thermal datasets and publish generated arrays atomically."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .validation import validate_dataset

_ARRAY_NAMES = tuple(f"{prefix}_{split}" for split in ("train", "val") for prefix in ("x", "y"))
_DIRECTORY_FILES = ("metadata.json", *(f"{name}.npy" for name in _ARRAY_NAMES))


def _file_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _file_identity(stat):
    # On Windows, path stat and descriptor fstat can expose different ctime
    # semantics. Compare ctime only within the same API, not across the two.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def _stable_file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        initial = _file_signature(os.fstat(stream.fileno()))
        digest = hashlib.file_digest(stream, "sha256").digest()
        final_stat = os.fstat(stream.fileno())
        if initial != _file_signature(final_stat) or _file_identity(final_stat) != _file_identity(
            path.stat()
        ):
            raise ValueError("Dataset changed while being read; keep source files immutable")
    return digest


def dataset_fingerprint(path: str | Path) -> str:
    """Hash the dataset's canonical files while detecting concurrent replacements."""
    path = Path(path)
    if path.is_file():
        return _stable_file_digest(path).hex()
    paths = [path / name for name in _DIRECTORY_FILES]
    signatures = {file: _file_signature(file.stat()) for file in paths}
    hasher = hashlib.sha256()
    for file in paths:
        hasher.update(file.name.encode("utf-8") + b"\0")
        hasher.update(_stable_file_digest(file))
    if signatures != {file: _file_signature(file.stat()) for file in paths}:
        raise ValueError("Dataset changed while being read; keep source files immutable")
    return hasher.hexdigest()


def load_dataset_snapshot(path: str | Path) -> tuple[dict[str, np.ndarray], dict, str]:
    """Load validated arrays and the fingerprint of the same source snapshot.

    Directory arrays remain read-only maps; their files must stay immutable for
    as long as the returned arrays are used. NPZ arrays are materialized in RAM.
    """
    path = Path(path)
    arrays = {}
    try:
        if path.is_dir():
            paths = [path / name for name in _DIRECTORY_FILES]
            signatures = {file: _file_signature(file.stat()) for file in paths}
            fingerprint = dataset_fingerprint(path)
            metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            for name in _ARRAY_NAMES:
                array = np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                if isinstance(array, np.lib.npyio.NpzFile):
                    array.close()
                    raise ValueError(f"{name}.npy must contain a single NPY array")
                arrays[name] = array
            validate_dataset(arrays, metadata)
            if signatures != {file: _file_signature(file.stat()) for file in paths}:
                raise ValueError("Dataset changed while being loaded; keep source files immutable")
        else:
            with path.open("rb") as stream:
                initial = _file_signature(os.fstat(stream.fileno()))
                fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                archive = np.load(stream, allow_pickle=False)
                if not isinstance(archive, np.lib.npyio.NpzFile):
                    raise ValueError("A dataset file must be an NPZ archive")
                with archive as data:
                    if "metadata_json" not in data:
                        raise ValueError("Dataset needs versioned metadata_json with an InputSpec")
                    if not set(_ARRAY_NAMES).issubset(data.files):
                        raise ValueError("Dataset needs input and target arrays for both splits")
                    metadata = json.loads(str(data["metadata_json"].item()))
                    arrays = {name: data[name] for name in _ARRAY_NAMES}
                final_stat = os.fstat(stream.fileno())
                if initial != _file_signature(final_stat) or _file_identity(
                    final_stat
                ) != _file_identity(path.stat()):
                    raise ValueError(
                        "Dataset changed while being loaded; keep source files immutable"
                    )
            validate_dataset(arrays, metadata)
    except BaseException:
        _close_maps(arrays, flush=False, suppress_errors=True)
        raise
    return arrays, metadata, fingerprint


def load_dataset(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load NPZ arrays or validated read-only NPY maps, preserving the public API."""
    arrays, metadata, _ = load_dataset_snapshot(path)
    return arrays, metadata


def _close_maps(arrays, *, flush=True, suppress_errors=False):
    first_error = None
    for array in arrays.values():
        mapping = getattr(array, "_mmap", None)
        if mapping is None:
            continue
        try:
            if flush:
                array.flush()
        except BaseException as error:
            first_error = first_error or error
        finally:
            try:
                mapping.close()
            except BaseException as error:
                first_error = first_error or error
    if first_error is not None and not suppress_errors:
        raise first_error


@contextmanager
def open_dataset(path: str | Path) -> Iterator[tuple[dict[str, np.ndarray], dict, str]]:
    """Yield arrays, metadata and SHA-256. Maps and derived views expire on exit."""
    arrays, metadata, fingerprint = load_dataset_snapshot(path)
    # Keep ownership of the original maps even if a caller edits the dictionary.
    owned = arrays.copy()
    try:
        yield arrays, metadata, fingerprint
    except BaseException:
        _close_maps(owned, flush=False, suppress_errors=True)
        raise
    else:
        _close_maps(owned, flush=False)


@contextmanager
def dataset_writer(
    path: str | Path, metadata: dict, storage: str | None
) -> Iterator[dict[str, np.memmap]]:
    """Stage the generated square grids and close all maps before publication."""
    destination = Path(path)
    storage = storage or ("npz" if destination.suffix.lower() == ".npz" else "directory")
    if storage not in {"npz", "directory"}:
        raise ValueError("storage must be npz or directory")
    if storage == "npz" and destination.suffix.lower() != ".npz":
        raise ValueError("NPZ output must have the .npz extension")
    if storage == "directory" and destination.exists():
        raise FileExistsError("Dataset directory already exists; choose a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    n = metadata["n"]
    with tempfile.TemporaryDirectory(prefix="thermoai-data-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        arrays = {}
        try:
            for split, count in metadata["split_sizes"].items():
                arrays[f"x_{split}"] = np.lib.format.open_memmap(
                    staged / f"x_{split}.npy", mode="w+", dtype=np.float32, shape=(count, 6, n, n)
                )
                arrays[f"y_{split}"] = np.lib.format.open_memmap(
                    staged / f"y_{split}.npy", mode="w+", dtype=np.float32, shape=(count, 1, n, n)
                )
            yield arrays.copy()
            (staged / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            output = staged
            if storage == "npz":
                output = Path(temporary) / "dataset.npz"
                np.savez_compressed(output, **arrays, metadata_json=np.array(json.dumps(metadata)))
        except BaseException:
            _close_maps(arrays, suppress_errors=True)
            raise
        _close_maps(arrays)
        os.replace(output, destination)
