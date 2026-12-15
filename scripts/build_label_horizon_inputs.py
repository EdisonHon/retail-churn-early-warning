"""Build or verify the common inputs for the 30-, 60-, and 90-day experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.data.label_horizons import (
    HORIZON_INPUTS,
    build_label_horizon_inputs,
    check_label_horizon_inputs,
)
from retail_churn.training.primary_protocol import DEFAULT_PROTOCOL, load_primary_protocol


def main() -> None:
    """Prepare and verify the matched inputs without fitting a model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=HORIZON_INPUTS)
    parser.add_argument(
        "--check-only", action="store_true", help="Verify saved inputs without writing."
    )
    args = parser.parse_args()

    primary = load_primary_protocol(args.protocol)
    if not args.check_only:
        print(build_label_horizon_inputs(primary, args.output_root))
    receipt = check_label_horizon_inputs(primary, args.output_root)
    print("Verified paired input samples, offline splits, and training-only preprocessing.")
    for horizon, splits in receipt["splits_per_gap"].items():
        print(f"{horizon}-day label (counts per warning gap)")
        for split, counts in splits.items():
            rate = counts["positives"] / counts["rows"]
            print(
                f"  {split}: {counts['weeks']} weeks, {counts['rows']:,} rows, {rate:.2%} positive"
            )


if __name__ == "__main__":
    main()
