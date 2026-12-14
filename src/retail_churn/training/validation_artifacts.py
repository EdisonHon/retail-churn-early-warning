"""Write the prediction artifacts shared by tabular and sequence validation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd


@contextmanager
def stage_validation_run(destination: Path) -> Iterator[Path]:
    """Publish the directory of artifacts together, preserving an existing run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".validation-", dir=destination.parent) as temporary_dir:
        staging = Path(temporary_dir)
        yield staging
        if destination.exists():
            raise FileExistsError(f"A validation run already exists at {destination}.")
        staging.rename(destination)


def write_validation_artifacts(
    directory: Path,
    *,
    predictions: pd.DataFrame,
    threshold: float,
    metrics: dict[str, float | None],
    run_config: dict[str, Any],
) -> None:
    """Save the common validation predictions, selected threshold, and run settings."""
    predictions.to_parquet(directory / "validation_predictions.parquet", index=False)
    (directory / "validation_metrics.json").write_text(
        json.dumps({"threshold": threshold, **metrics}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (directory / "run_config.json").write_text(
        json.dumps(run_config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
