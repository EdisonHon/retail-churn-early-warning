"""Prepare and evaluate the expanded one-purchase-day cohort."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from retail_churn.data.expanded_cohort import DEFAULT_EXPANDED_INPUTS, build_expanded_dataset
from retail_churn.evaluation.expanded_cohort_results import (
    DEFAULT_EXPANDED_TABLE,
    EXPANDED_SIX_TABLE,
    write_expanded_cohort_comparison,
)
from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.training.expanded_cohort import (
    DEFAULT_EXPANDED_OUTPUT,
    EXPANDED_MODELS,
    EXPANDED_SIX_MODELS,
    EXPANDED_SIX_OUTPUT,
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
    parser.add_argument(
        "--model-set",
        choices=("four", "six"),
        default="four",
        help="Model set for the expanded cohort (default: four).",
    )
    parser.add_argument("--output-root", type=Path, help="Override the model set output directory.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--table", type=Path, help="Override the model set comparison table.")
    args = parser.parse_args()

    if args.model_set == "six":
        models = EXPANDED_SIX_MODELS
        default_output, other_output = EXPANDED_SIX_OUTPUT, DEFAULT_EXPANDED_OUTPUT
        default_table, other_table = EXPANDED_SIX_TABLE, DEFAULT_EXPANDED_TABLE
    else:
        models = EXPANDED_MODELS
        default_output, other_output = DEFAULT_EXPANDED_OUTPUT, EXPANDED_SIX_OUTPUT
        default_table, other_table = DEFAULT_EXPANDED_TABLE, EXPANDED_SIX_TABLE
    output_root = args.output_root or default_output
    table = args.table or default_table
    if output_root.resolve() in (args.primary_output.resolve(), other_output.resolve()):
        parser.error("Use an output directory reserved for the selected expanded model set.")
    if args.action == "report" and table.resolve() == other_table.resolve():
        parser.error("Use a comparison table reserved for the selected expanded model set.")
    primary = load_primary_protocol(args.protocol)
    if args.action == "build":
        print(build_expanded_dataset(primary, args.inputs_root))
        return

    selection = read_locked_selection(primary, args.primary_output, args.selection)
    protocol = expanded_cohort_protocol(primary, selection, args.inputs_root, models=models)
    if args.action == "freeze":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        print(freeze_expanded_validation(protocol, output_root, device=args.device))
        return

    if args.action == "test":
        lock = output_root / FROZEN_VALIDATION_FILENAME
        print(evaluate_frozen_primary(protocol, output_root, lock, device=args.device))
        return

    if args.action == "report":
        print(
            write_expanded_cohort_comparison(
                primary, args.primary_output, protocol, output_root, table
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
        count = run_final_validation(protocol, jobs, output_root, device=args.device)
        print(f"Completed {count} new expanded-cohort validation fits.")

    status = final_validation_status(protocol, jobs, output_root)
    print("; ".join(f"{len(paths)} {state}" for state, paths in status.items()))
    for path in status["conflict"]:
        print(f"Conflict: {path.as_posix()}")


if __name__ == "__main__":
    main()
