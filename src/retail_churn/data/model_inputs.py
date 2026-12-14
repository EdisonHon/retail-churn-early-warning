"""Read aligned tabular and weekly inputs from the prepared dataset."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from retail_churn.features.rfm_trend import BASELINE_FEATURES
from retail_churn.features.weekly import FEATURE_NAMES, SEQUENCE_LENGTH
from retail_churn.utils.paths import PROJECT_ROOT, project_path

ACTIVE_SPLITS = ("train", "validation", "test")
PURGE_SPLITS = ("purge_train_validation", "purge_validation_test")
SPLIT_BOUNDARIES = (("train", "validation"), ("validation", "test"))
WEEKLY_VARIANTS = {
    "standard": "weekly_preprocessed",
    "no_clipping": "weekly_no_clipping",
}
DATE_COLUMNS = ("TargetStart", "TargetEnd", "ObservationStart", "ObservationEnd")
METADATA_COLUMNS = ("SampleID", "CustomerID", "WarningGapDays", "Split", "Label", *DATE_COLUMNS)
ONE_DAY = pd.Timedelta(1, unit="D")


@dataclass(frozen=True)
class ModelInputBatch:
    """Hold one active split and gap, with all fields in the same SampleID order."""

    metadata: pd.DataFrame
    tabular: pd.DataFrame
    weekly: np.ndarray
    labels: np.ndarray


class ModelInputs:
    """Open and validate saved model inputs once for repeated split and gap selection."""

    def __init__(
        self, config_path: Path | None = None, *, weekly_variant: str = "standard"
    ) -> None:
        """Read metadata and RFM features, and memory-map the requested weekly array."""
        if weekly_variant not in WEEKLY_VARIANTS:
            raise ValueError(f"Unknown weekly input variant: {weekly_variant!r}.")

        self.weekly_variant = weekly_variant
        config_path = config_path or PROJECT_ROOT / "configs/data.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        paths = config["paths"]
        framing = config["temporal_framing"]
        self.warning_gap_days = tuple(sorted(framing["warning_gap_days"]))

        # 1. Check the shared index and the time boundaries before loading feature values.
        metadata = pd.read_parquet(project_path(paths["weekly_metadata"]), columns=METADATA_COLUMNS)
        _validate_sample_ids(metadata, len(metadata), "Weekly metadata")
        _validate_metadata(metadata, framing)
        self._metadata = metadata.sort_values("SampleID", ignore_index=True)

        # 2. Index the RFM table by SampleID so physical row order cannot affect the join.
        tabular = pd.read_parquet(
            project_path(paths["baseline_features"]), columns=["SampleID", *BASELINE_FEATURES]
        )
        _validate_sample_ids(tabular, len(metadata), "RFM features")
        if not np.isfinite(tabular[list(BASELINE_FEATURES)].to_numpy(dtype=np.float64)).all():
            raise ValueError("RFM features must contain only finite values.")
        self._tabular = tabular.set_index("SampleID").loc[:, list(BASELINE_FEATURES)]

        # 3. Keep the weekly array read-only and use SampleID as its row index.
        schema = json.loads(project_path(paths["weekly_schema"]).read_text(encoding="utf-8"))
        if (
            schema["shape_order"] != ["sample", "relative_week", "feature"]
            or schema["sequence_length"] != SEQUENCE_LENGTH
            or tuple(schema["feature_names"]) != FEATURE_NAMES
        ):
            raise ValueError("Weekly schema has an unexpected sequence shape or feature order.")

        weekly_path = project_path(paths[WEEKLY_VARIANTS[weekly_variant]])
        weekly = np.load(weekly_path, mmap_mode="r", allow_pickle=False)
        if weekly.shape != (len(metadata), SEQUENCE_LENGTH, len(FEATURE_NAMES)):
            raise ValueError("Weekly array shape must match the sample index and sequence schema.")
        if weekly.dtype != np.float32 or not np.isfinite(weekly).all():
            raise ValueError("Weekly features must contain only finite float32 values.")
        self._weekly = weekly

    def select(self, split: str, warning_gap_days: int) -> ModelInputBatch:
        """Return aligned features and binary labels for one train, validation, or test split."""
        if split not in ACTIVE_SPLITS:
            raise ValueError(f"Expected an active split {ACTIVE_SPLITS}, got {split!r}.")
        if warning_gap_days not in self.warning_gap_days:
            raise ValueError(f"Unknown warning gap: {warning_gap_days!r}.")

        # Use explicit IDs for both representations and keep metadata out of feature columns.
        selected = self._metadata["Split"].eq(split) & self._metadata["WarningGapDays"].eq(
            warning_gap_days
        )
        metadata = self._metadata.loc[selected].reset_index(drop=True)
        sample_ids = metadata["SampleID"].to_numpy()
        return ModelInputBatch(
            metadata=metadata,
            tabular=self._tabular.loc[sample_ids],
            weekly=self._weekly[sample_ids],
            labels=metadata["Label"].to_numpy(dtype=np.int8, copy=True),
        )

    def split_counts(self) -> pd.DataFrame:
        """Return row counts by warning gap and active split."""
        active = self._metadata.loc[self._metadata["Split"].isin(ACTIVE_SPLITS)]
        counts = active.groupby(["WarningGapDays", "Split"]).size().unstack()
        return counts.loc[list(self.warning_gap_days), list(ACTIVE_SPLITS)]

    def target_week_counts(self) -> pd.Series:
        """Return the number of distinct target weeks in each active split."""
        return self._metadata.groupby("Split")["TargetStart"].nunique().loc[list(ACTIVE_SPLITS)]

    def label_availability(self) -> pd.DataFrame:
        """Report next-split warning weeks that start before prior labels are fully observed."""
        rows = []
        for previous, following in SPLIT_BOUNDARIES:
            previous_dates = self._metadata.loc[self._metadata["Split"].eq(previous), "TargetEnd"]
            # The target end is inclusive. Labels are fully observed from the next day.
            available_on = previous_dates.max() + ONE_DAY
            next_weeks = self._metadata.loc[self._metadata["Split"].eq(following)].drop_duplicates(
                ["TargetStart", "WarningGapDays"]
            )
            for gap, weeks in next_weeks.groupby("WarningGapDays", sort=True):
                warning_dates = weeks["ObservationEnd"] + ONE_DAY
                rows.append(
                    {
                        "previous_split": previous,
                        "next_split": following,
                        "warning_gap_days": gap,
                        "previous_labels_available_on": available_on,
                        "first_warning_date": warning_dates.min(),
                        "warning_weeks_before_labels_available": int(
                            warning_dates.lt(available_on).sum()
                        ),
                    }
                )
        return pd.DataFrame(rows)


def _validate_sample_ids(rows: pd.DataFrame, size: int, source: str) -> None:
    """Ensure the file has exactly one integer key per position in the weekly array."""
    sample_ids = rows["SampleID"]
    if (
        len(rows) != size
        or not pd.api.types.is_integer_dtype(sample_ids)
        or sample_ids.isna().any()
        or not sample_ids.is_unique
        or sample_ids.min() != 0
        or sample_ids.max() != size - 1
    ):
        raise ValueError(
            f"{source} must have a unique SampleID for every array row from 0 to {size - 1}."
        )


def _validate_metadata(metadata: pd.DataFrame, framing: dict[str, Any]) -> None:
    """Check the paired cohort, inclusive windows, and chronological split boundaries."""
    for column in DATE_COLUMNS:
        metadata[column] = pd.to_datetime(metadata[column])
    if metadata.isna().any(axis=None) or not metadata["Label"].isin([0, 1]).all():
        raise ValueError(
            "Sample metadata must have complete keys, dates, splits, and binary labels."
        )

    # 1. Check that every customer-target pair appears once per gap with the same label.
    expected_gaps = set(framing["warning_gap_days"])
    pair_columns = ["CustomerID", "TargetStart"]
    if (
        set(metadata["WarningGapDays"]) != expected_gaps
        or metadata.duplicated([*pair_columns, "WarningGapDays"]).any()
    ):
        raise ValueError(
            "Expected unique customer-target-gap keys for the configured warning gaps."
        )
    pairs = metadata.groupby(pair_columns)["Label"].agg(["size", "nunique"])
    if not pairs["size"].eq(len(expected_gaps)).all() or not pairs["nunique"].eq(1).all():
        raise ValueError(
            "Each customer and target date must share one label across all warning gaps."
        )

    # 2. Verify the inclusive window lengths and their exact separation.
    observation_length = pd.Timedelta(framing["observation_days"] - 1, unit="D")
    target_length = pd.Timedelta(framing["primary_inactivity_horizon_days"] - 1, unit="D")
    gaps = pd.to_timedelta(metadata["WarningGapDays"], unit="D")
    if (
        not (metadata["ObservationEnd"] - metadata["ObservationStart"]).eq(observation_length).all()
        or not (metadata["TargetEnd"] - metadata["TargetStart"]).eq(target_length).all()
        or not (metadata["TargetStart"] - metadata["ObservationEnd"]).eq(gaps + ONE_DAY).all()
    ):
        raise ValueError("Observation and target dates must match the configured windows and gaps.")

    # 3. Keep each target date in one partition and reject overlapping label windows.
    splits = set(metadata["Split"])
    if (
        not set(ACTIVE_SPLITS) <= splits <= {*ACTIVE_SPLITS, *PURGE_SPLITS}
        or metadata.groupby("TargetStart")["Split"].nunique().ne(1).any()
    ):
        raise ValueError("Each target date must belong to one recognized split or purge partition.")
    for previous, following in SPLIT_BOUNDARIES:
        last_end = metadata.loc[metadata["Split"].eq(previous), "TargetEnd"].max()
        next_start = metadata.loc[metadata["Split"].eq(following), "TargetStart"].min()
        if last_end >= next_start:
            raise ValueError(f"Label windows overlap at the {previous} and {following} boundary.")
