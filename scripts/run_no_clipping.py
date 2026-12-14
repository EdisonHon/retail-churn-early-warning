"""Run the matched no-clipping sensitivity experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from retail_churn.evaluation.no_clipping_results import (
    DEFAULT_NO_CLIPPING_TABLE,
    write_no_clipping_comparison,
)
from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.training.no_clipping import (
    DEFAULT_NO_CLIPPING_OUTPUT,
    check_no_clipping_inputs,
    freeze_no_clipping_validation,
    no_clipping_protocol,
    no_clipping_runs,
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
    """Fit, freeze, score, or summarize the matched no-clipping arm."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "fit", "freeze", "test", "report"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--primary-output", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_NO_CLIPPING_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--table", type=Path, default=DEFAULT_NO_CLIPPING_TABLE)
    args = parser.parse_args()

    if args.output_root.resolve() == args.primary_output.resolve():
        parser.error("Use a separate experiment output directory for the no-clipping arm.")
    primary = load_primary_protocol(args.protocol)
    selected = read_locked_selection(primary, args.primary_output, args.selection)
    protocol = no_clipping_protocol(primary, selected)
    jobs = no_clipping_runs(protocol)

    if args.action == "plan":
        for job in jobs:
            print(job.relative_path.as_posix())
        print(f"{len(jobs)} paired no-clipping fits")
        return

    if args.action == "freeze":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        print(freeze_no_clipping_validation(protocol, args.output_root, device=args.device))
        return

    if args.action == "test":
        lock = args.output_root / FROZEN_VALIDATION_FILENAME
        print(evaluate_frozen_primary(protocol, args.output_root, lock, device=args.device))
        return

    if args.action == "report":
        print(
            write_no_clipping_comparison(
                primary, args.primary_output, protocol, args.output_root, args.table
            )
        )
        return

    if args.action == "fit":
        check_no_clipping_inputs(protocol)
        print("The input variants have matching samples and labels at all four gaps.", flush=True)
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        completed = run_final_validation(protocol, jobs, args.output_root, device=args.device)
        print(f"Completed {completed} new no-clipping validation fits.")

    status = final_validation_status(protocol, jobs, args.output_root)
    print("; ".join(f"{len(paths)} {state}" for state, paths in status.items()))
    for path in status["conflict"]:
        print(f"Conflict: {path.as_posix()}")


if __name__ == "__main__":
    main()
