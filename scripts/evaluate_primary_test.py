"""Evaluate the primary test split after all validation choices are frozen."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)


def main() -> None:
    """Read the frozen manifest and submit it to the independent test evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock", type=Path, required=True, help="Complete frozen validation manifest."
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    path = evaluate_frozen_primary(protocol, args.output_root, args.lock, device=args.device)
    print(f"Saved the frozen primary test evaluation to {path}")


if __name__ == "__main__":
    main()
