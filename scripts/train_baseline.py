"""Fit one tabular baseline and save its validation predictions and metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.training.tabular_baseline import BASELINE_MODELS, run_baseline_validation


def main() -> None:
    """Read a model, warning gap, and seed from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=BASELINE_MODELS, required=True)
    parser.add_argument("--warning-gap-days", type=int, required=True)
    parser.add_argument("--seed", type=int, help="Override the seed in configs/experiment.yaml.")
    parser.add_argument("--data-config", type=Path, help="Path to the data configuration.")
    args = parser.parse_args()

    path = run_baseline_validation(
        args.model, args.warning_gap_days, data_config_path=args.data_config, seed=args.seed
    )
    print(f"Saved the baseline validation run to {path}")


if __name__ == "__main__":
    main()
