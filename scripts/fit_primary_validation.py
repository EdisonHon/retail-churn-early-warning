"""Plan, inspect, or fit the remaining seeds in the primary configuration lock."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from retail_churn.training.primary_final_validation import (
    final_validation_runs,
    final_validation_status,
    read_locked_selection,
    run_final_validation,
)
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    PRIMARY_MODELS,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import DEFAULT_SELECTION


def main() -> None:
    """Resume training and validation for the selected reporting seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "run"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--model", choices=PRIMARY_MODELS, action="append")
    parser.add_argument("--gap", type=int, choices=(0, 7, 14, 30), action="append")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    protocol = load_primary_protocol(args.protocol)
    selection = read_locked_selection(protocol, args.output_root, args.selection)
    jobs = [
        job
        for job in final_validation_runs(protocol, selection)
        if (args.model is None or job.model in args.model)
        and (args.gap is None or job.gap in args.gap)
    ]
    if args.action == "plan":
        print(f"{len(jobs)} validation fits from the primary configuration lock")
        for job in jobs:
            print(job.relative_path.as_posix(), json.dumps(job.model_config, sort_keys=True))
        return

    if args.action == "run":
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        completed = run_final_validation(protocol, jobs, args.output_root, device=args.device)
        print(f"Completed {completed} new validation fits.")

    status = final_validation_status(protocol, jobs, args.output_root)
    print("; ".join(f"{len(paths)} {state}" for state, paths in status.items()))
    for path in status["conflict"]:
        print(f"Conflict: {path.as_posix()}")


if __name__ == "__main__":
    main()
