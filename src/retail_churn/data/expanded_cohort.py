"""Build the one-purchase-day cohort on the primary experiment's target weeks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from retail_churn.data.model_inputs import ACTIVE_SPLITS
from retail_churn.features.preprocessing import preprocess_weekly
from retail_churn.features.rfm_trend import BASELINE_FEATURES, build_baseline_features
from retail_churn.features.weekly import build_weekly_feature_array
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.validation_artifacts import stage_validation_run
from retail_churn.utils.paths import PROJECT_ROOT, project_path

DEFAULT_EXPANDED_INPUTS = PROJECT_ROOT / "data/processed/expanded_cohort"
DATA_CONFIG_FILENAME = "data.yaml"
COHORT_RECEIPT_FILENAME = "dataset_receipt.json"
COHORT_KEYS = ("CustomerID", "TargetStart", "WarningGapDays")
SHARED_FIELDS = (
    "TargetEnd",
    "ObservationStart",
    "ObservationEnd",
    "EligibilityPurchaseDays",
    "PrimaryCohort",
    "Split",
    "Label",
)
ARTIFACTS = {
    "weekly_metadata": "weekly_sequence_metadata.parquet",
    "weekly_schema": "weekly_sequence_schema.json",
    "baseline_features": "rfm_trend_features.parquet",
    "weekly_preprocessed": "weekly_sequence_preprocessed.npy",
    "weekly_preprocessing_parameters": "weekly_preprocessing_parameters.json",
}


def _sha256(path: Path) -> str:
    """Hash a saved dataset artifact without loading its bytes into memory."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _repository_path(path: Path) -> str:
    """Use portable repository-relative paths for the default artifact locations."""
    absolute = path.resolve()
    return (
        absolute.relative_to(PROJECT_ROOT).as_posix()
        if absolute.is_relative_to(PROJECT_ROOT)
        else absolute.as_posix()
    )


def build_expanded_metadata(
    framing: pd.DataFrame, primary_metadata: pd.DataFrame, minimum_days: int
) -> pd.DataFrame:
    """Assign qualified rows to the established target-week splits and verify their overlap."""
    # 1. Use the primary week assignments, including the purged weeks.
    weeks = primary_metadata[["TargetStart", "Split"]].drop_duplicates()
    eligible = framing.loc[framing["EligibilityPurchaseDays"].ge(minimum_days)]
    if not weeks["TargetStart"].is_unique or set(weeks["TargetStart"]) != set(
        eligible["TargetStart"]
    ):
        raise ValueError(
            "Expanded eligibility must cover the same target weeks and split boundaries."
        )
    metadata = eligible.merge(weeks, on="TargetStart", validate="many_to_one")
    metadata = metadata.sort_values(
        ["TargetStart", "CustomerID", "WarningGapDays"], ignore_index=True
    )
    if metadata.duplicated(list(COHORT_KEYS)).any() or len(metadata) <= len(primary_metadata):
        raise ValueError("Expected a strictly larger cohort with unique customer-target-gap keys.")

    # 2. Confirm that every established row retains the same dates, split, and label.
    shared_columns = [*COHORT_KEYS, *SHARED_FIELDS]
    established = metadata.loc[metadata["PrimaryCohort"], shared_columns].reset_index(drop=True)
    expected = primary_metadata.sort_values("SampleID")[shared_columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(established, expected, obj="established cohort overlap")
    metadata.insert(0, "SampleID", np.arange(len(metadata), dtype=np.int64))
    return metadata


def _verify_shared_features(
    metadata: pd.DataFrame,
    primary_metadata: pd.DataFrame,
    weekly: np.ndarray,
    tabular: pd.DataFrame,
    primary_paths: dict[str, str],
) -> None:
    """Confirm that raw features on the shared rows match before training-only scaling."""
    expanded_ids = metadata.loc[metadata["PrimaryCohort"], "SampleID"].to_numpy()
    primary_ids = primary_metadata["SampleID"].sort_values().to_numpy()
    before_weekly = np.load(
        project_path(primary_paths["weekly_features"]), mmap_mode="r", allow_pickle=False
    )
    np.testing.assert_array_equal(weekly[expanded_ids], before_weekly[primary_ids])

    columns = list(BASELINE_FEATURES)
    before_rfm = pd.read_parquet(project_path(primary_paths["baseline_features"])).set_index(
        "SampleID"
    )
    after_rfm = tabular.set_index("SampleID")
    pd.testing.assert_frame_equal(
        after_rfm.loc[expanded_ids, columns].reset_index(drop=True),
        before_rfm.loc[primary_ids, columns].reset_index(drop=True),
        obj="RFM and trend features on shared samples",
    )


def _active_split_counts(metadata: pd.DataFrame, protocol: PrimaryProtocol) -> dict:
    """Record per-gap counts and check that the larger cohort and labels are gap invariant."""
    counts = {}
    for split in ACTIVE_SPLITS:
        rows = metadata.loc[metadata["Split"].eq(split)]
        by_gap = rows.groupby("WarningGapDays")["Label"].agg(rows="size", positives="sum")
        if tuple(by_gap.index) != protocol.gaps or by_gap.nunique().ne(1).any():
            raise ValueError(f"Expanded cohort counts are not paired across gaps for {split}.")
        counts[split] = {
            "weeks": int(rows["TargetStart"].nunique()),
            "rows": int(by_gap.iloc[0]["rows"]),
            "positives": int(by_gap.iloc[0]["positives"]),
        }
    return counts


def read_expanded_dataset(
    primary: PrimaryProtocol, output_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the generated input configuration and saved artifacts before reuse."""
    config_path = output_root / DATA_CONFIG_FILENAME
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    receipt = json.loads((output_root / COHORT_RECEIPT_FILENAME).read_text(encoding="utf-8"))
    if receipt["primary_protocol"] != primary.fingerprint or receipt["minimum_purchase_days"] != 1:
        raise ValueError("Expanded dataset receipt does not match the primary protocol.")
    if receipt["data_config_sha256"] != _sha256(config_path):
        raise ValueError("Expanded dataset configuration checksum does not match.")
    for key, filename in ARTIFACTS.items():
        expected = output_root / filename
        if project_path(config["paths"][key]).resolve() != expected.resolve():
            raise ValueError(
                f"Expanded input configuration points outside the prepared cohort for {key}."
            )
        if _sha256(expected) != receipt["artifact_sha256"][filename]:
            raise ValueError(f"Expanded cohort artifact checksum does not match {filename}.")
    return config, receipt


def build_expanded_dataset(primary: PrimaryProtocol, output_root: Path) -> Path:
    """Prepare expanded tabular and weekly inputs, fitting transforms only on training rows."""
    config_path = output_root / DATA_CONFIG_FILENAME
    if output_root.exists():
        read_expanded_dataset(primary, output_root)
        return config_path

    primary_config = yaml.safe_load(primary.data_config.read_text(encoding="utf-8"))
    paths = primary_config["paths"]
    minimum_days = primary_config["temporal_framing"]["robustness_min_history_purchase_days"]
    if minimum_days != 1:
        raise ValueError("This cohort sensitivity uses a one-purchase-day minimum.")
    original = pd.read_parquet(project_path(paths["weekly_metadata"]))
    metadata = build_expanded_metadata(
        pd.read_parquet(project_path(paths["framing_index"])), original, minimum_days
    )
    counts = _active_split_counts(metadata, primary)

    weekly = build_weekly_feature_array(
        metadata, pd.read_parquet(project_path(paths["transactions"]))
    )
    tabular = build_baseline_features(
        metadata, pd.read_parquet(project_path(paths["invoice_events"])), weekly
    )
    _verify_shared_features(metadata, original, weekly, tabular, paths)
    preprocessed, parameters = preprocess_weekly(
        weekly, metadata, primary_config["preprocessing"], clip=True
    )

    config = {
        "paths": {key: _repository_path(output_root / name) for key, name in ARTIFACTS.items()},
        "temporal_framing": primary_config["temporal_framing"],
        "preprocessing": primary_config["preprocessing"],
        "cohort": {"minimum_purchase_days": minimum_days, "primary_protocol": primary.fingerprint},
    }
    with stage_validation_run(output_root) as staging:
        metadata.to_parquet(staging / ARTIFACTS["weekly_metadata"], index=False, compression="zstd")
        tabular.to_parquet(
            staging / ARTIFACTS["baseline_features"], index=False, compression="zstd"
        )
        np.save(staging / ARTIFACTS["weekly_preprocessed"], preprocessed, allow_pickle=False)
        (staging / ARTIFACTS["weekly_schema"]).write_bytes(
            project_path(paths["weekly_schema"]).read_bytes()
        )
        (staging / ARTIFACTS["weekly_preprocessing_parameters"]).write_text(
            json.dumps({"schema_version": 1, "standard": parameters}, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        staged_config = staging / DATA_CONFIG_FILENAME
        staged_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        receipt = {
            "primary_protocol": primary.fingerprint,
            "minimum_purchase_days": minimum_days,
            "split_counts_per_gap": counts,
            "established_rows_checked": len(original),
            "data_config_sha256": _sha256(staged_config),
            "artifact_sha256": {name: _sha256(staging / name) for name in ARTIFACTS.values()},
        }
        (staging / COHORT_RECEIPT_FILENAME).write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return config_path
