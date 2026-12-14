"""Fit and apply weekly preprocessing separately for each warning gap."""

from __future__ import annotations

import numpy as np
import pandas as pd

from retail_churn.features.weekly import FEATURE_NAMES


def _transform(values: np.ndarray, parameters: dict) -> np.ndarray:
    """Apply the configured clipping and log transforms before scaling."""
    result = values.astype(np.float64, copy=True)
    for name, ceiling in parameters["clip_upper"].items():
        col = FEATURE_NAMES.index(name)
        result[..., col] = np.minimum(result[..., col], ceiling)
    log_cols = [FEATURE_NAMES.index(name) for name in parameters["log1p_features"]]
    result[..., log_cols] = np.log1p(result[..., log_cols])
    return result


def transform_weekly(values: np.ndarray, parameters: dict) -> np.ndarray:
    """Apply frozen parameters for one gap using the stored feature order."""
    if tuple(parameters["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Unexpected weekly feature order.")
    result = _transform(values, parameters)
    result -= parameters["mean"]
    result /= parameters["scale"]
    return result.astype(np.float32)


def preprocess_weekly(
    weekly: np.ndarray, metadata: pd.DataFrame, config: dict, *, clip: bool
) -> tuple[np.ndarray, dict]:
    """Fit parameters per gap using training rows and return a SampleID-aligned array.

    The fitted parameters are also returned for reproducible transformation.
    """
    if config["fit_on_split"] != "train" or config["scale_features"] != "all":
        raise ValueError("Expected training-only fit and all-feature scaling.")
    if len(weekly) != len(metadata) or not np.array_equal(
        metadata["SampleID"].to_numpy(), np.arange(len(metadata))
    ):
        raise ValueError("Weekly rows must align with contiguous SampleIDs.")
    if not np.isfinite(weekly).all() or np.any(weekly < 0):
        raise ValueError("Raw weekly features must be finite and non-negative.")
    transformed = np.empty(weekly.shape, dtype=np.float32)
    by_gap = {}
    for gap, rows in metadata.groupby("WarningGapDays", sort=True, dropna=False):
        # 1. Select only training sequences for the current gap.
        train_ids = rows.loc[rows["Split"].eq("train"), "SampleID"].to_numpy()
        if not len(train_ids):
            raise ValueError(f"No training rows for warning gap {gap}.")
        training = weekly[train_ids]
        # 2. Fit clipping limits and scaling statistics using the training sequences.
        clip_upper = {
            name: float(np.quantile(training[..., FEATURE_NAMES.index(name)], config["clip_quantile"]))
            for name in config["clip_features"]
        } if clip else {}
        parameters = {
            "feature_names": list(FEATURE_NAMES),
            "fit_split": "train",
            "fit_sequences": len(train_ids),
            "clip_upper": clip_upper,
            "log1p_features": list(config["log1p_features"]),
        }
        fit_values = _transform(training, parameters)
        parameters["mean"] = fit_values.mean(axis=(0, 1)).tolist()
        scale = fit_values.std(axis=(0, 1))
        parameters["scale"] = np.where(scale > 0, scale, 1.0).tolist()
        # 3. Apply the frozen parameters to all rows for the gap to preserve alignment.
        sample_ids = rows["SampleID"].to_numpy()
        transformed[sample_ids] = transform_weekly(weekly[sample_ids], parameters)
        by_gap[str(int(gap))] = parameters
    if not np.isfinite(transformed).all():
        raise AssertionError("Transformed weekly features contain non-finite values.")
    return transformed, by_gap
