"""Generate versioned thermal datasets, including memory-mapped NPY storage."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .contracts import CHANNELS, InputSpec
from .solver import HeatProblem, solve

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
                arrays[name] = np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            _validate_dataset(arrays, metadata)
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
                    metadata = json.loads(str(data["metadata_json"].item()))
                    arrays = {name: data[name] for name in _ARRAY_NAMES}
                final_stat = os.fstat(stream.fileno())
                if initial != _file_signature(final_stat) or _file_identity(
                    final_stat
                ) != _file_identity(path.stat()):
                    raise ValueError(
                        "Dataset changed while being loaded; keep source files immutable"
                    )
            _validate_dataset(arrays, metadata)
    except BaseException:
        _close_maps(arrays, flush=False, suppress_errors=True)
        raise
    return arrays, metadata, fingerprint


def load_dataset(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load NPZ arrays or validated read-only NPY maps, preserving the public API."""
    arrays, metadata, _ = load_dataset_snapshot(path)
    return arrays, metadata


def _validate_dataset(arrays, metadata):
    if (
        not isinstance(metadata, dict)
        or type(metadata.get("dataset_schema_version")) is not int
        or metadata.get("dataset_schema_version") != 1
    ):
        raise ValueError("Unsupported dataset schema; regenerate or explicitly migrate legacy data")
    spec = InputSpec.from_dict(metadata.get("input_spec"))
    if metadata.get("channels") != list(CHANNELS) or metadata.get("domain") != list(spec.domain):
        raise ValueError("Dataset channel and domain metadata must match its InputSpec")
    split_sizes = metadata.get("split_sizes")
    if not isinstance(split_sizes, dict) or set(split_sizes) != {"train", "val"}:
        raise ValueError("Dataset metadata must declare training and validation split sizes")
    shape = None
    for split in ("train", "val"):
        x, y = arrays[f"x_{split}"], arrays[f"y_{split}"]
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != 6 or min(x.shape[2:]) < 3:
            raise ValueError(f"x_{split} must be nonempty N6HW")
        if y.shape != (len(x), 1, *x.shape[2:]):
            raise ValueError(f"y_{split} must be N1HW on the same grid")
        if y.dtype.kind not in "fiu":
            raise ValueError(f"y_{split} must contain real numeric temperatures")
        if type(split_sizes[split]) is not int or split_sizes[split] != len(x):
            raise ValueError(f"Dataset split_sizes[{split!r}] disagrees with its arrays")
        if shape is not None and x.shape[2:] != shape:
            raise ValueError("Training and validation grids must match")
        shape = x.shape[2:]
        if "n" in metadata and (
            type(metadata["n"]) is not int or x.shape[2:] != (metadata["n"], metadata["n"])
        ):
            raise ValueError("Dataset n metadata does not match its grid")
        for start in range(0, len(x), 16):
            batch = spec.validate(x[start : start + 16])
            with np.errstate(over="ignore", invalid="ignore"):
                target = np.asarray(y[start : start + 16], dtype=np.float32)
            if not np.isfinite(target).all():
                raise ValueError("Dataset targets must be finite and representable in float32")
            mask = batch[0, 3].astype(bool)
            if not np.allclose(target[:, 0][:, mask], batch[:, 2][:, mask], rtol=1e-5, atol=1e-6):
                raise ValueError("Target boundary temperatures do not match input boundary values")


def encode_problem(problem: HeatProblem, *, input_spec: InputSpec | None = None) -> np.ndarray:
    source, boundary = problem.arrays()
    if any(kind != "dirichlet" for kind in problem.boundary_types):
        raise ValueError("FNO inputs require Dirichlet boundaries")
    xx, yy = np.meshgrid(
        np.linspace(0, problem.lx, problem.nx), np.linspace(0, problem.ly, problem.ny)
    )
    mask = np.zeros_like(source)
    mask[[0, -1], :] = 1
    mask[:, [0, -1]] = 1
    values = np.stack(
        [np.full_like(source, problem.k), source, boundary * mask, mask, xx, yy]
    ).astype(np.float32)
    spec = input_spec or InputSpec(
        domain=(0, problem.lx, 0, problem.ly),
        conductivity_range=None,
        source_range=None,
        boundary_range=None,
    )
    return spec.validate(values[None])[0]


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


def generate_dataset(path, *, n=33, train=512, val=128, seed=1729, storage=None) -> dict:
    for name, value, minimum in (("n", n, 5), ("train", train, 1), ("val", val, 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    n, train, val, seed = map(int, (n, train, val, seed))
    destination = Path(path)
    storage = storage or ("npz" if destination.suffix.lower() == ".npz" else "directory")
    if storage not in {"npz", "directory"}:
        raise ValueError("storage must be npz or directory")
    if storage == "npz" and destination.suffix.lower() != ".npz":
        raise ValueError("NPZ output must have the .npz extension")
    if storage == "directory" and destination.exists():
        raise FileExistsError("Dataset directory already exists; choose a new output directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    spec = InputSpec()
    metadata = {
        "dataset_schema_version": 1,
        "input_spec": spec.to_dict(),
        "seed": seed,
        "n": n,
        "channels": list(CHANNELS),
        "split_sizes": {"train": train, "val": val},
        "equation": "-k*Laplacian(T)=Q",
        "domain": list(spec.domain),
        "label_solver": "C++ CG, float64; storage float32",
        "boundary_order": "left,right,bottom,top; bottom/top own corners",
        "distribution": {
            "conductivity": [0.5, 2.0],
            "source_amplitude": [-20, 20],
            "source_center": [0.2, 0.8],
            "source_width": [0.08, 0.25],
            "boundary_temperature": [-1, 1],
        },
    }
    xx, yy = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    with tempfile.TemporaryDirectory(prefix="thermoai-data-", dir=destination.parent) as temporary:
        staged = Path(temporary) / "dataset"
        staged.mkdir()
        arrays = {}
        try:
            for split, count, stream in zip(
                ("train", "val"), (train, val), np.random.SeedSequence(seed).spawn(2)
            ):
                arrays[f"x_{split}"] = np.lib.format.open_memmap(
                    staged / f"x_{split}.npy", mode="w+", dtype=np.float32, shape=(count, 6, n, n)
                )
                arrays[f"y_{split}"] = np.lib.format.open_memmap(
                    staged / f"y_{split}.npy", mode="w+", dtype=np.float32, shape=(count, 1, n, n)
                )
                rng = np.random.default_rng(stream)
                for index in range(count):
                    k = rng.uniform(0.5, 2.0)
                    amplitude = rng.uniform(-20, 20)
                    cx, cy = rng.uniform(0.2, 0.8, size=2)
                    width = rng.uniform(0.08, 0.25)
                    left, right, bottom, top = rng.uniform(-1, 1, size=4)
                    source = amplitude * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * width**2))
                    boundary = np.zeros((n, n))
                    boundary[:, 0], boundary[:, -1] = left, right
                    boundary[0, :], boundary[-1, :] = bottom, top
                    problem = HeatProblem(n, n, k=k, source=source, boundary=boundary)
                    result = solve(problem, method="cg", backend="cpu", atol=1e-8)
                    arrays[f"x_{split}"][index] = encode_problem(problem, input_spec=spec)
                    arrays[f"y_{split}"][index] = result.temperature[None]
            (staged / "metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            if storage == "npz":
                output = Path(temporary) / "dataset.npz"
                np.savez_compressed(output, **arrays, metadata_json=np.array(json.dumps(metadata)))
        except BaseException:
            _close_maps(arrays, suppress_errors=True)
            raise
        # Complete all writes and release every mapping before publishing either
        # storage format. A flush failure must leave an existing output intact.
        _close_maps(arrays)
        if storage == "npz":
            os.replace(output, destination)
        if storage == "directory":
            os.replace(staged, destination)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/thermal.npz"))
    parser.add_argument("--format", choices=("npz", "directory"), dest="storage")
    parser.add_argument("--n", type=int, default=33)
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--val", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    print(
        json.dumps(
            generate_dataset(
                args.output,
                n=args.n,
                train=args.train,
                val=args.val,
                seed=args.seed,
                storage=args.storage,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
