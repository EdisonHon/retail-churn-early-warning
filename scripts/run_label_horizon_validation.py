"""Plan, fit, or freeze validation runs for the matched inactivity horizons."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from retail_churn.data.label_horizons import HORIZON_INPUTS, HORIZONS
from retail_churn.training.label_horizon_validation import (
    ENDPOINT_GAPS,
    HORIZON_OUTPUT,
    MIDPOINT_GAP,
    label_horizon_protocols,
)
from retail_churn.training.primary_final_validation import (
    final_validation_status,
    locked_model_runs,
    read_locked_selection,
    run_final_validation,
)
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import DEFAULT_SELECTION
from retail_churn.training.primary_validation_lock import freeze_validation_runs


def main() -> None:
    """Run the selected train and validation stage at the endpoints or the 14-day gap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "status", "fit", "freeze"))
    parser.add_argument(
        "--horizon", type=int, choices=HORIZONS, help="Select one inactivity horizon."
    )
    parser.add_argument(
        "--gap", type=int, choices=(MIDPOINT_GAP,), help="Run only the 14-day extension."
    )
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--primary-output", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--inputs-root", type=Path, default=HORIZON_INPUTS)
    parser.add_argument("--output-root", type=Path, default=HORIZON_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    horizons = (args.horizon,) if args.horizon is not None else HORIZONS
    gaps = ENDPOINT_GAPS if args.gap is None else (args.gap,)
    # Keep the existing endpoint manifests immutable when adding the midpoint fits.
    output_root = args.output_root if args.gap is None else args.output_root / f"gap_{args.gap}d"
    primary_output = args.primary_output.resolve()
    if output_root.resolve().is_relative_to(primary_output):
        parser.error("Use a separate output root for the matched horizon validation fits.")
    primary = load_primary_protocol(args.protocol)
    selection = read_locked_selection(primary, args.primary_output, args.selection)
    protocols = label_horizon_protocols(primary, selection, args.inputs_root, gaps=gaps)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    for horizon in horizons:
        output = output_root / f"horizon_{horizon}d"
        if output.resolve().is_relative_to(primary_output):
            parser.error("Use a separate output directory for each matched horizon.")
        protocol = protocols[horizon]
        jobs = locked_model_runs(protocol)
        print(f"{horizon}-day horizon", flush=True)

        if args.action == "plan":
            for job in jobs:
                print(job.relative_path.as_posix())
            print(f"{len(jobs)} planned fits")
            continue

        if args.action == "fit":
            count = run_final_validation(protocol, jobs, output, device=args.device)
            print(f"Completed {count} new validation fits.")

        status = final_validation_status(protocol, jobs, output)
        print("; ".join(f"{len(paths)} {state}" for state, paths in status.items()))
        for path in status["conflict"]:
            print(f"Conflict: {path.as_posix()}")

        if args.action == "freeze":
            if status["pending"] or status["conflict"]:
                raise ValueError(
                    f"Freezing the {horizon}-day horizon requires every validation fit."
                )
            lock = freeze_validation_runs(
                protocol,
                output,
                validation_paths={
                    (job.model, job.gap, job.seed): job.relative_path for job in jobs
                },
                model_configs={
                    name: configs[0] for name, configs in protocol.model_candidates.items()
                },
                device=args.device,
            )
            print(lock)


if __name__ == "__main__":
    main()
