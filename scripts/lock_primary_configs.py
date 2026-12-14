"""Lock the best candidate per model from the complete validation grid."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import (
    DEFAULT_SELECTION,
    select_primary_configurations,
    write_primary_selection,
)


def main() -> None:
    """Read the screening artifacts, save the lock, and report the six winners."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    selection = select_primary_configurations(protocol, args.output_root)
    write_primary_selection(selection, args.selection)
    print(f"Primary configuration lock: {args.selection}")
    for model, winner in selection["models"].items():
        print(
            f"{model}: candidate {winner['candidate']:02}, "
            f"mean validation AP {winner['mean_validation_average_precision']:.6f}"
        )


if __name__ == "__main__":
    main()
