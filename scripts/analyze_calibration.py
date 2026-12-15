"""Summarize probability calibration from saved primary test predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.calibration import write_calibration_analysis
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME
from retail_churn.utils.paths import PROJECT_ROOT


def main() -> None:
    """Audit the saved test predictions and generate the calibration artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--reports-root", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    lock = args.output_root / FROZEN_VALIDATION_FILENAME
    for path in write_calibration_analysis(protocol, args.output_root, lock, args.reports_root):
        print(path)


if __name__ == "__main__":
    main()
