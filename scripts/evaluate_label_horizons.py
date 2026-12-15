"""Score the frozen horizon experiments or regenerate their audited AP table."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.data.label_horizons import HORIZON_INPUTS
from retail_churn.evaluation.label_horizon_results import (
    DEFAULT_HORIZON_TABLE,
    horizon_test_groups,
    score_label_horizon_tests,
    write_label_horizon_summary,
)
from retail_churn.training.label_horizon_validation import HORIZON_OUTPUT
from retail_churn.training.primary_final_validation import read_locked_selection
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import DEFAULT_SELECTION


def main() -> None:
    """Apply only the frozen validation locks or summarize saved test predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("test", "report"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--primary-output", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--inputs-root", type=Path, default=HORIZON_INPUTS)
    parser.add_argument("--output-root", type=Path, default=HORIZON_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--table", type=Path, default=DEFAULT_HORIZON_TABLE)
    args = parser.parse_args()

    if args.output_root.resolve().is_relative_to(args.primary_output.resolve()):
        parser.error("Use a separate output root for the matched horizon experiment.")
    primary = load_primary_protocol(args.protocol)
    selection = read_locked_selection(primary, args.primary_output, args.selection)
    groups = horizon_test_groups(primary, selection, args.inputs_root, args.output_root)
    if any(
        group.output.resolve().is_relative_to(args.primary_output.resolve()) for group in groups
    ):
        parser.error("Use separate test directories for the matched horizon experiment.")

    if args.action == "test":
        for directory in score_label_horizon_tests(groups, device=args.device):
            print(directory)
    else:
        print(write_label_horizon_summary(groups, primary, args.primary_output, args.table))


if __name__ == "__main__":
    main()
