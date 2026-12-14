"""Check the saved held-out test artifacts without running model inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)


def main() -> None:
    """Verify saved test samples, frozen cutoffs, and metrics for every result slot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, required=True, help="Frozen validation manifest.")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    summary = audit_primary_test(protocol, args.output_root, args.lock)
    print(
        f"Verified {summary.slots} test result slots and {summary.prediction_files} prediction files."
    )
    print(
        f"Checked {summary.stored_prediction_rows:,} stored prediction rows "
        f"covering {summary.logical_prediction_rows:,} rows across result slots."
    )


if __name__ == "__main__":
    main()
