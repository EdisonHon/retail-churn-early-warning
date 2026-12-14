"""Download the UCI Online Retail II dataset."""

from __future__ import annotations

import argparse

from retail_churn.data.download import acquire_dataset


def main() -> None:
    """Download the raw archive and report the verified workbook paths."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Replace existing raw files.")
    args = parser.parse_args()
    metadata = acquire_dataset(force=args.force)
    for key, value in metadata.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()

