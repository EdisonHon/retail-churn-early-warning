"""Check saved model inputs and report split and warning dates without writing data."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.data.model_inputs import WEEKLY_VARIANTS, ModelInputs


def main() -> None:
    """Load one variant, enforce the input contract, and print the split diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Path to the data configuration.")
    parser.add_argument(
        "--weekly-variant",
        choices=WEEKLY_VARIANTS,
        default="standard",
        help="Saved weekly input variant to check.",
    )
    args = parser.parse_args()
    inputs = ModelInputs(args.config, weekly_variant=args.weekly_variant)

    print(f"Active sample counts ({args.weekly_variant})")
    print(inputs.split_counts().to_string())
    print("\nLabel availability at the split boundaries")
    print(inputs.label_availability().to_string(index=False))


if __name__ == "__main__":
    main()
