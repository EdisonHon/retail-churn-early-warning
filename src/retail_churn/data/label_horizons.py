"""Prepare 30-, 60-, and 90-day labels on one primary-aligned calendar."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from retail_churn.data.download import sha256_file
from retail_churn.data.model_inputs import (
    ACTIVE_SPLITS,
    METADATA_COLUMNS,
    PURGE_SPLITS,
    SPLIT_BOUNDARIES,
    ModelInputs,
)
from retail_churn.features.preprocessing import preprocess_weekly
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.validation_artifacts import stage_validation_run
from retail_churn.utils.paths import PROJECT_ROOT, project_path

HORIZONS = (30, 60, 90)
HORIZON_INPUTS = PROJECT_ROOT / "data/processed/label_horizons"
RECEIPT_FILENAME = "dataset_receipt.json"
CONFIG_FILENAME = "data.yaml"
METADATA_FILENAME = "weekly_sequence_metadata.parquet"
PAIR_KEYS = ["CustomerID", "TargetStart"]
SHARED_ARTIFACTS = {
    "baseline_features": "rfm_trend_features.parquet",
    "weekly_schema": "weekly_sequence_schema.json",
    "weekly_preprocessed": "weekly_sequence_preprocessed.npy",
    "weekly_preprocessing_parameters": "weekly_preprocessing_parameters.json",
}
SOURCE_KEYS = (
    "weekly_metadata",
    "weekly_features",
    "baseline_features",
    "weekly_schema",
    "invoice_events",
)


def matched_horizon_calendar(
    primary: pd.DataFrame, last_purchase: pd.Timestamp, longest_horizon: int
) -> pd.DataFrame:
    """Keep the primary split starts and extend both purge intervals for the longest label."""
    calendar = primary[["TargetStart", "Split"]].drop_duplicates().sort_values("TargetStart")
    if not calendar["TargetStart"].is_unique:
        raise ValueError("Each primary target week must have one split assignment.")
    span = pd.Timedelta(longest_horizon - 1, unit="D")
    calendar = calendar.loc[calendar["TargetStart"].le(last_purchase - span)].copy()
    if not set(ACTIVE_SPLITS) <= set(calendar["Split"]):
        raise ValueError("The longest horizon must retain weeks in every primary split.")

    # Move the tail of each earlier split into its existing purge interval.
    for (previous, following), purge in zip(SPLIT_BOUNDARIES, PURGE_SPLITS, strict=True):
        following_start = calendar.loc[calendar["Split"].eq(following), "TargetStart"].min()
        overlaps = calendar["TargetStart"].ge(following_start - span)
        calendar.loc[calendar["Split"].eq(previous) & overlaps, "Split"] = purge

    purge_weeks = math.ceil(longest_horizon / 7) - 1
    if not calendar["TargetStart"].diff().iloc[1:].eq(pd.Timedelta(7, unit="D")).all() or any(
        calendar["Split"].eq(purge).sum() != purge_weeks for purge in PURGE_SPLITS
    ):
        raise ValueError("The matched calendar must have weekly anchors and full purge intervals.")
    if set(ACTIVE_SPLITS).difference(calendar["Split"]):
        raise ValueError("Purging the longest horizon emptied an active split.")
    return calendar.reset_index(drop=True)


def label_horizon_metadata(
    primary: pd.DataFrame, events: pd.DataFrame
) -> tuple[dict[int, pd.DataFrame], pd.Timestamp]:
    """Label each retained customer and target using the first valid purchase on or after it."""
    # 1. Match one future purchase date per eligible customer and target, independent of gap.
    purchases = events.loc[events["IsValidPurchase"], ["CustomerID", "PurchaseDate"]].copy()
    purchases["NextPurchase"] = pd.to_datetime(purchases.pop("PurchaseDate")).dt.normalize()
    if purchases.empty or purchases.isna().any(axis=None):
        raise ValueError("Horizon labels require valid purchases with complete customer dates.")
    purchases["CustomerID"] = purchases["CustomerID"].astype(primary["CustomerID"].dtype)
    purchases = purchases.drop_duplicates().sort_values(["NextPurchase", "CustomerID"])
    last_purchase = purchases["NextPurchase"].max()
    calendar = matched_horizon_calendar(primary, last_purchase, max(HORIZONS))
    retained = primary.drop(columns="Split").merge(
        calendar, on="TargetStart", validate="many_to_one"
    )
    retained = retained.sort_values("SampleID", ignore_index=True)
    pairs = retained[PAIR_KEYS].drop_duplicates().sort_values(["TargetStart", "CustomerID"])
    next_purchases = pd.merge_asof(
        pairs,
        purchases,
        by="CustomerID",
        left_on="TargetStart",
        right_on="NextPurchase",
        direction="forward",
    )
    joined = retained.merge(next_purchases, on=PAIR_KEYS, how="left", validate="many_to_one")

    # 2. Use inclusive labels, verify their nesting, and replay the original 60-day labels.
    metadata = {}
    previous = None
    for horizon in HORIZONS:
        ends = joined["TargetStart"] + pd.Timedelta(horizon - 1, unit="D")
        labels = (joined["NextPurchase"].isna() | joined["NextPurchase"].gt(ends)).astype("int64")
        if previous is not None and not labels.le(previous).all():
            raise ValueError("Positive inactivity labels must be nested across horizons.")
        if horizon == 60:
            np.testing.assert_array_equal(labels, joined["Label"], err_msg="Primary 60-day labels")
            np.testing.assert_array_equal(ends, joined["TargetEnd"], err_msg="Primary target ends")
        metadata[horizon] = joined.assign(TargetEnd=ends, Label=labels).loc[
            :, list(METADATA_COLUMNS)
        ]
        previous = labels
    return metadata, last_purchase


def _artifact_paths(horizon: int) -> dict[str, Path]:
    """Resolve the shared feature files and the metadata unique to one horizon."""
    return {key: Path(name) for key, name in SHARED_ARTIFACTS.items()} | {
        "weekly_metadata": Path(f"horizon_{horizon}d") / METADATA_FILENAME
    }


def _source_paths(primary: PrimaryProtocol) -> tuple[dict[str, Any], dict[str, Path]]:
    """Read the original input settings and resolve only the required local artifacts."""
    config = yaml.safe_load(primary.data_config.read_text(encoding="utf-8"))
    framing = config["temporal_framing"]
    if (
        primary.weekly_variant != "standard"
        or framing["primary_inactivity_horizon_days"] != 60
        or tuple(framing["robustness_inactivity_horizon_days"]) != (30, 90)
    ):
        raise ValueError("Horizon sensitivity requires the approved primary 60-day dataset.")
    return config, {key: project_path(config["paths"][key]) for key in SOURCE_KEYS}


def _split_counts(rows: pd.DataFrame) -> dict[str, dict[str, int | str]]:
    """Record dates and counts for one gap of the matched dataset."""
    return {
        split: {
            "first_target": values["TargetStart"].min().date().isoformat(),
            "last_target": values["TargetStart"].max().date().isoformat(),
            "weeks": int(values["TargetStart"].nunique()),
            "rows": len(values),
            "positives": int(values["Label"].sum()),
        }
        for split, values in rows.groupby("Split", sort=False)
    }


def build_label_horizon_inputs(primary: PrimaryProtocol, output_root: Path) -> Path:
    """Save the matched horizon metadata and one copy of the aligned feature inputs."""
    if output_root.exists():
        return output_root / RECEIPT_FILENAME

    config, sources = _source_paths(primary)
    original = pd.read_parquet(sources["weekly_metadata"])
    events = pd.read_parquet(
        sources["invoice_events"], columns=["CustomerID", "PurchaseDate", "IsValidPurchase"]
    )
    metadata, last_purchase = label_horizon_metadata(original, events)

    # 1. Reindex the retained primary features and fit weekly transforms once for the common train split.
    primary_ids = metadata[60]["SampleID"].to_numpy(copy=True)
    for rows in metadata.values():
        rows["SampleID"] = np.arange(len(rows), dtype=np.int64)
    raw = np.load(sources["weekly_features"], mmap_mode="r", allow_pickle=False)[primary_ids]
    baseline = pd.read_parquet(sources["baseline_features"]).set_index(
        "SampleID", verify_integrity=True
    )
    baseline = baseline.loc[primary_ids].reset_index(drop=True)
    baseline.insert(0, "SampleID", metadata[60]["SampleID"])
    weekly, parameters = preprocess_weekly(raw, metadata[60], config["preprocessing"], clip=True)

    # 2. Publish all three configs, the common features, and their checksums together.
    output_root = output_root.resolve()
    portable_root = (
        output_root.relative_to(PROJECT_ROOT)
        if output_root.is_relative_to(PROJECT_ROOT)
        else output_root
    )
    with stage_validation_run(output_root) as staging:
        shared_paths = {key: staging / name for key, name in SHARED_ARTIFACTS.items()}
        baseline.to_parquet(shared_paths["baseline_features"], index=False, compression="zstd")
        np.save(shared_paths["weekly_preprocessed"], weekly, allow_pickle=False)
        shared_paths["weekly_schema"].write_bytes(sources["weekly_schema"].read_bytes())
        shared_paths["weekly_preprocessing_parameters"].write_text(
            json.dumps({"schema_version": 1, "standard": parameters}, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        counts = {}
        for horizon, rows in metadata.items():
            paths = _artifact_paths(horizon)
            metadata_path = staging / paths["weekly_metadata"]
            metadata_path.parent.mkdir()
            rows.to_parquet(metadata_path, index=False, compression="zstd")
            variant = {
                "paths": {key: (portable_root / name).as_posix() for key, name in paths.items()},
                "temporal_framing": config["temporal_framing"]
                | {"primary_inactivity_horizon_days": horizon},
                "preprocessing": config["preprocessing"],
                "matched_horizon_sensitivity": {
                    "primary_protocol": primary.fingerprint,
                    "horizons": list(HORIZONS),
                },
            }
            metadata_path.with_name(CONFIG_FILENAME).write_text(
                yaml.safe_dump(variant, sort_keys=False), encoding="utf-8"
            )
            counts[str(horizon)] = _split_counts(
                rows.loc[rows["WarningGapDays"].eq(primary.gaps[0])]
            )
        receipt = {
            "schema_version": 1,
            "primary_protocol": primary.fingerprint,
            "last_valid_purchase": last_purchase.date().isoformat(),
            "source_sha256": {key: sha256_file(path) for key, path in sources.items()},
            "artifact_sha256": {
                path.relative_to(staging).as_posix(): sha256_file(path)
                for path in sorted(staging.rglob("*"))
                if path.is_file()
            },
            "splits_per_gap": counts,
        }
        (staging / RECEIPT_FILENAME).write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
        )
    return output_root / RECEIPT_FILENAME


def check_label_horizon_inputs(primary: PrimaryProtocol, output_root: Path) -> dict[str, Any]:
    """Validate saved files, split counts, and exact sample alignment across all horizons."""
    receipt = json.loads((output_root / RECEIPT_FILENAME).read_text(encoding="utf-8"))
    if receipt["schema_version"] != 1 or receipt["primary_protocol"] != primary.fingerprint:
        raise ValueError("Horizon input receipt must match the primary protocol.")
    primary_config, sources = _source_paths(primary)
    if receipt["source_sha256"] != {key: sha256_file(path) for key, path in sources.items()}:
        raise ValueError("The primary inputs differ from the matched horizon dataset sources.")

    required = set()
    for horizon in HORIZONS:
        paths = _artifact_paths(horizon)
        required.update(paths.values())
        required.add(paths["weekly_metadata"].with_name(CONFIG_FILENAME))
    if receipt["artifact_sha256"] != {
        path.as_posix(): sha256_file(output_root / path) for path in required
    }:
        raise ValueError("The saved horizon input files differ from the preparation receipt.")

    primary_rows = pd.read_parquet(sources["weekly_metadata"], columns=list(METADATA_COLUMNS))
    parameters = json.loads(
        (output_root / SHARED_ARTIFACTS["weekly_preprocessing_parameters"]).read_text(
            encoding="utf-8"
        )
    )["standard"]
    paired = None
    previous_labels = None
    retained_columns = [
        column for column in METADATA_COLUMNS if column not in {"TargetEnd", "Label"}
    ]
    for horizon in HORIZONS:
        paths = _artifact_paths(horizon)
        config_path = paths["weekly_metadata"].with_name(CONFIG_FILENAME)
        config = yaml.safe_load((output_root / config_path).read_text(encoding="utf-8"))
        expected_framing = primary_config["temporal_framing"] | {
            "primary_inactivity_horizon_days": horizon
        }
        if (
            config["temporal_framing"] != expected_framing
            or config["preprocessing"] != primary_config["preprocessing"]
            or any(
                project_path(config["paths"][key]).resolve() != (output_root / path).resolve()
                for key, path in paths.items()
            )
        ):
            raise ValueError(f"The saved {horizon}-day config must use the matched dataset files.")
        train_counts = ModelInputs(output_root / config_path).split_counts()["train"]
        rows = pd.read_parquet(output_root / paths["weekly_metadata"])
        expected = receipt["splits_per_gap"][str(horizon)]
        for gap in primary.gaps:
            at_gap = rows.loc[rows["WarningGapDays"].eq(gap)]
            if _split_counts(at_gap) != expected:
                raise ValueError(f"Saved split counts differ for horizon {horizon}, gap {gap}.")
            fit = parameters[str(gap)]
            if fit["fit_split"] != "train" or fit["fit_sequences"] != train_counts.loc[gap]:
                raise ValueError(f"Unexpected weekly preprocessing training rows for gap {gap}.")
        if paired is not None:
            pd.testing.assert_frame_equal(
                rows[retained_columns], paired, obj="matched horizon rows"
            )
            if not rows["Label"].le(previous_labels).all():
                raise ValueError("Saved horizon labels are not nested.")
        paired = rows[retained_columns]
        previous_labels = rows["Label"]
        if horizon == 60:
            # The matched test rows are a strict subset of the original primary test split.
            keys = [*PAIR_KEYS, "WarningGapDays"]
            fields = [*keys, "TargetEnd", "ObservationStart", "ObservationEnd", "Label"]
            original_test = primary_rows.loc[primary_rows["Split"].eq("test"), fields].set_index(
                keys
            )
            matched_test = rows.loc[rows["Split"].eq("test"), fields].set_index(keys)
            pd.testing.assert_frame_equal(matched_test, original_test.loc[matched_test.index])
    return receipt
