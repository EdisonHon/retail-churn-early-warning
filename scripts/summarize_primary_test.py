"""Create the publishable aggregate tables and figure for the held-out test."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.primary_results import write_primary_results
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.utils.paths import PROJECT_ROOT


def main() -> None:
    """Audit the saved test outputs and write the primary test results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="Frozen validation manifest.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--reports-root", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    for path in write_primary_results(protocol, args.output_root, args.lock, args.reports_root):
        print(path)


if __name__ == "__main__":
    main()
