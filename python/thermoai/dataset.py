"""Compatibility imports for the thermal dataset API and module entry point."""

from .data import (
    dataset_fingerprint,
    encode_problem,
    generate_dataset,
    load_dataset,
    load_dataset_snapshot,
    open_dataset,
    validate_dataset,
)

__all__ = [
    "dataset_fingerprint",
    "encode_problem",
    "generate_dataset",
    "load_dataset",
    "load_dataset_snapshot",
    "open_dataset",
    "validate_dataset",
    "main",
]


def main() -> None:
    from .cli import generate_data_main

    generate_data_main()


if __name__ == "__main__":
    main()
