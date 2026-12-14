"""Fit one recurrent model and save its best validation checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from retail_churn.models.recurrent import RECURRENT_ENCODERS
from retail_churn.training.recurrent_validation import run_recurrent_validation


def main() -> None:
    """Read the model, warning gap, and optional smoke-run settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RECURRENT_ENCODERS, required=True)
    parser.add_argument("--warning-gap-days", type=int, required=True)
    parser.add_argument("--seed", type=int, help="Override the seed in configs/experiment.yaml.")
    parser.add_argument("--data-config", type=Path, help="Path to the data configuration.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-epochs", type=int, help="Override the epoch limit for this run.")
    args = parser.parse_args()

    path = run_recurrent_validation(
        args.model,
        args.warning_gap_days,
        data_config_path=args.data_config,
        seed=args.seed,
        device=args.device,
        max_epochs=args.max_epochs,
    )
    print(f"Saved the sequence validation run to {path}")


if __name__ == "__main__":
    main()
