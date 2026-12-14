"""Installed CLI entry points; optional ML dependencies are imported on demand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def generate_data_main() -> None:
    from .data import generate_dataset

    parser = argparse.ArgumentParser(description="Generate versioned thermal datasets")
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


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train versioned thermal FNO ensembles")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--members", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--modes", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--padding", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    args = parser.parse_args()
    from .ml import train_ensemble

    information = train_ensemble(
        args.data,
        args.output,
        members=args.members,
        epochs=args.epochs,
        batch_size=args.batch_size,
        width=args.width,
        modes=args.modes,
        depth=args.depth,
        padding=args.padding,
        device=args.device,
        threads=args.threads,
        seed=args.seed,
        patience=args.patience,
        learning_rate=args.learning_rate,
    )
    for member in information:
        print(f"Saved {args.output / member['checkpoint']} (best epoch {member['best_epoch']})")


def predict_main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict temperature and uncalibrated ensemble spread"
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="NPY array or NPZ file containing N6HW fields"
    )
    parser.add_argument(
        "--key", help="Array key for NPZ; without this option, use 'input', then 'x'"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="append",
        required=True,
        help="Repeat this option for an ensemble",
    )
    parser.add_argument("--output", type=Path, default=Path("prediction.npz"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-policy", choices=("resident", "sequential"), default="resident")
    parser.add_argument(
        "--allow-extrapolation",
        action="store_true",
        help="Override numeric training ranges; physical input checks remain enabled",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must be a .npz file")
    if args.input.suffix.lower() not in {".npz", ".npy"}:
        parser.error("--input must be a .npy or .npz file")
    if args.key and args.input.suffix.lower() != ".npz":
        parser.error("--key applies only to NPZ input")
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output files must be different")
    import torch

    from .ml import PredictorSession

    torch.set_num_threads(args.threads)
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input, allow_pickle=False) as data:
            key = args.key or next((name for name in ("input", "x") if name in data), None)
            if key is None or key not in data:
                parser.error(
                    "NPZ needs an 'input' or 'x' array, or specify --key (for example --key x_val)"
                )
            # NPZ access already materializes an independent ndarray. Another
            # full copy doubles peak memory without extending its lifetime.
            inputs = data[key]
    else:
        inputs = np.load(args.input, mmap_mode="r", allow_pickle=False)
    try:
        with PredictorSession(
            args.checkpoint,
            device=args.device,
            batch_size=args.batch_size,
            memory_policy=args.memory_policy,
            allow_extrapolation=args.allow_extrapolation,
        ) as session:
            session.predict_to_file(inputs, args.output)
    finally:
        mapping = getattr(inputs, "_mmap", None)
        if mapping is not None:
            mapping.close()
    print(f"Saved {args.output}; std is uncalibrated ensemble disagreement")
