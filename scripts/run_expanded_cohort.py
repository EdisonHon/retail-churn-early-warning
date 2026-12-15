"""Prepare and evaluate the expanded one-purchase-day cohort."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from retail_churn.data.expanded_cohort import DEFAULT_EXPANDED_INPUTS, build_expanded_dataset
from retail_churn.evaluation.expanded_cohort_results import (
    DEFAULT_EXPANDED_TABLE,
    write_expanded_cohort_comparison,
)
from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.training.expanded_cohort import (
    DEFAULT_EXPANDED_OUTPUT,
    expanded_cohort_protocol,
    expanded_cohort_runs,
    freeze_expanded_validation,
)
from retail_churn.training.primary_final_validation import (
    final_validation_status,
    read_locked_selection,
    run_final_validation,
)
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import DEFAULT_SELECTION
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME


def main() -> None:
    """Run the requested stage of the expanded-cohort comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("build", "plan", "status", "fit", "freeze", "test", "report")
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--primary-output", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--inputs-root", type=Path, default=DEFAULT_EXPANDED_INPUTS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_EXPANDED_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--table", type=Path, default=DEFAULT_EXPANDED_TABLE)
    args = parser.parse_args()

    if args.output_root.resolve() == args.primary_output.resolve():
        parser.error("Use a separate experiment output directory for the expanded cohort.")
    primary = load_primary_protocol(args.protocol)
    if args.action == "build":
        print(build_expanded_dataset(primary, args.inputs_root))
        return

    selection = read_locked_selection(primary, args.primary_output, args.selection)
    protocol = expanded_cohort_protocol(primary, selection, args.inputs_root)
    if args.action == "freeze":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        print(freeze_expanded_validation(protocol, args.output_root, device=args.device))
        return

    if args.action == "test":
        lock = args.output_root / FROZEN_VALIDATION_FILENAME
        print(evaluate_frozen_primary(protocol, args.output_root, lock, device=args.device))
        return

    if args.action == "report":
        print(
            write_expanded_cohort_comparison(
                primary, args.primary_output, protocol, args.output_root, args.table
            )
        )
        return

    jobs = expanded_cohort_runs(protocol)
    if args.action == "plan":
        for split, counts in protocol.splits.items():
            print(split, counts)
        for job in jobs:
            print(job.relative_path.as_posix())
        print(f"{len(jobs)} expanded-cohort fits")
        return

    if args.action == "fit":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        count = run_final_validation(protocol, jobs, args.output_root, device=args.device)
        print(f"Completed {count} new expanded-cohort validation fits.")

    status = final_validation_status(protocol, jobs, args.output_root)
    print("; ".join(f"{len(paths)} {state}" for state, paths in status.items()))
    for path in status["conflict"]:
        print(f"Conflict: {path.as_posix()}")


if __name__ == "__main__":
    main()
