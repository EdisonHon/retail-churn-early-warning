"""Verify the final validation fits and freeze their checkpoints and thresholds."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from retail_churn.training.primary_final_validation import read_locked_selection
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    DEFAULT_PROTOCOL,
    load_primary_protocol,
)
from retail_churn.training.primary_selection import DEFAULT_SELECTION
from retail_churn.training.primary_validation_lock import freeze_primary_validation


def main() -> None:
    """Write the complete validation manifest after auditable checkpoint replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_PRIMARY_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    protocol = load_primary_protocol(args.protocol)
    selection = read_locked_selection(protocol, args.output_root, args.selection)
    path = freeze_primary_validation(protocol, selection, args.output_root, device=args.device)
    entries = json.loads(path.read_text(encoding="utf-8"))["runs"]
    fits = {entry["validation_run"] for entry in entries}
    print(f"Froze {len(entries)} result slots backed by {len(fits)} verified validation fits.")
    print(f"Frozen validation manifest: {path}")


if __name__ == "__main__":
    main()
