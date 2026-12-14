"""Audit saved held-out predictions and metrics against the frozen validation runs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isclose
from pathlib import Path

import pandas as pd

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.evaluation.checkpoint_predictions import checkpoint_sha256
from retail_churn.evaluation.metrics import PREDICTION_COLUMNS, evaluate_predictions
from retail_churn.evaluation.primary_test import read_frozen_runs
from retail_churn.training.primary_protocol import PrimaryProtocol

SLOT_COLUMNS = ("model", "warning_gap_days", "seed")


@dataclass(frozen=True)
class PrimaryTestAudit:
    """Count verified result slots and the prediction rows they reference."""

    slots: int
    prediction_files: int
    stored_prediction_rows: int
    logical_prediction_rows: int


def audit_primary_test(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path
) -> PrimaryTestAudit:
    """Verify the saved test artifacts and recompute metrics with the frozen cutoffs."""
    runs = read_frozen_runs(protocol, output_root, lock_file)
    directory = output_root / "test"
    expected_files = {run.test_prediction_path for run in runs}

    # 1. Verify the test receipt, result slot coverage, and prediction file inventory.
    receipt = json.loads((directory / "test_run.json").read_text(encoding="utf-8"))
    if not isinstance(receipt, dict):
        raise TypeError("The test run receipt must be a JSON object.")
    expected_receipt = {
        "primary_protocol": protocol.fingerprint,
        "frozen_validation_sha256": checkpoint_sha256(lock_file),
        "result_slots": len(runs),
        "physical_prediction_files": len(expected_files),
        "test_rows_per_gap": protocol.splits["test"]["rows"],
    }
    if receipt.get("weekly_variant", "standard") != protocol.weekly_variant or any(
        receipt.get(key) != value for key, value in expected_receipt.items()
    ):
        raise ValueError("The test run receipt does not match the frozen protocol and manifest.")

    scores = pd.read_csv(directory / "test_metrics.csv", float_precision="round_trip").set_index(
        list(SLOT_COLUMNS), verify_integrity=True
    )
    expected_slots = {(run.model, run.gap, run.seed) for run in runs}
    if set(scores.index) != expected_slots:
        raise ValueError("Test metrics must cover every frozen model, gap, and seed exactly once.")
    saved_files = {
        path.relative_to(directory) for path in directory.rglob("test_predictions.parquet")
    }
    if saved_files != expected_files:
        raise ValueError("The saved test prediction files do not match the frozen fits.")

    # 2. Reconstruct the ordered test metadata and check the matched cohort across gaps.
    inputs = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    protocol.check_split_sizes(inputs)
    metadata_columns = list(PREDICTION_COLUMNS[:-1])
    metadata = {gap: inputs.select("test", gap).metadata[metadata_columns] for gap in protocol.gaps}
    pair_keys = ["CustomerID", "TargetStart"]
    paired = {
        gap: rows[[*pair_keys, "Label"]].sort_values(pair_keys, ignore_index=True)
        for gap, rows in metadata.items()
    }
    for gap in protocol.gaps[1:]:
        pd.testing.assert_frame_equal(
            paired[gap], paired[protocol.gaps[0]], obj=f"paired test labels at gap {gap}"
        )

    # 3. Audit each probability file once and compare its metrics to every seed slot that uses it.
    audited: dict[Path, tuple[dict[str, float | None], int]] = {}
    logical_rows = 0
    for run in runs:
        slot = (run.model, run.gap, run.seed)
        record = scores.loc[slot]
        relative = run.test_prediction_path
        if (
            record["prediction_file"] != relative.as_posix()
            or record["fitted_seed"] != run.fitted_seed
            or record["threshold"] != run.threshold
        ):
            raise ValueError(
                f"Test result {slot} does not use its frozen fit, file, and validation cutoff."
            )

        if relative not in audited:
            predictions = pd.read_parquet(directory / relative)
            pd.testing.assert_frame_equal(
                predictions[metadata_columns],
                metadata[run.gap],
                obj=f"test samples in {relative.as_posix()}",
            )
            audited[relative] = evaluate_predictions(predictions, run.threshold), len(predictions)

        metrics, row_count = audited[relative]
        for name, value in metrics.items():
            stored = record[name]
            matches = (
                pd.isna(stored)
                if value is None
                else isclose(stored, value, rel_tol=1e-12, abs_tol=1e-12)
            )
            if not matches:
                raise ValueError(f"Saved test metric {name} does not replay for {slot}.")
        logical_rows += row_count

    return PrimaryTestAudit(
        slots=len(runs),
        prediction_files=len(audited),
        stored_prediction_rows=sum(row_count for _, row_count in audited.values()),
        logical_prediction_rows=logical_rows,
    )
