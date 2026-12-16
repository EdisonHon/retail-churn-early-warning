"""Customer-cluster bootstrap for the held-out primary comparisons."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from retail_churn.evaluation.metrics import PREDICTION_COLUMNS
from retail_churn.evaluation.primary_results import summarize_average_precision
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import (
    DEFAULT_PRIMARY_OUTPUT,
    PrimaryProtocol,
    load_primary_protocol,
)
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_TEST_DIR = DEFAULT_PRIMARY_OUTPUT / "test"
DEFAULT_SIGNIFICANCE_TABLE = PROJECT_ROOT / "reports/tables/primary_test_significance.csv"
BASELINES = ("logistic_regression", "xgboost")
FIT_KEYS = ["model", "warning_gap_days", "fitted_seed"]


def average_precision_columns(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return average precision for each score column, with ties sharing one threshold.

    This matches the step-wise definition used by scikit-learn.
    """
    labels = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64).reshape(len(labels), -1)
    result = np.empty(values.shape[1])
    for column in range(values.shape[1]):
        order, ends = _sorted_column(values[:, column])
        result[column] = _weighted_ap(
            np.ones(len(labels), dtype=np.int64), labels, [order], [ends]
        )[0]
    return result


def _sorted_column(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the descending sort order and the last row of each tied-score group."""
    order = np.argsort(-values, kind="stable")
    ordered = values[order]
    ends = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    return order, ends


def _weighted_ap(
    weights: np.ndarray, labels: np.ndarray, orders: list[np.ndarray], ends: list[np.ndarray]
) -> np.ndarray:
    """Return one weighted AP per score column for one bootstrap weight vector."""
    result = np.empty(len(orders))
    for column, order in enumerate(orders):
        row_weights = weights[order].astype(np.float64)
        total = row_weights.sum()
        positives = (row_weights * labels[order]).sum()
        if not total or not positives:
            result[column] = np.nan
            continue
        positive = np.cumsum(row_weights * labels[order])[ends[column]]
        predicted = np.cumsum(row_weights)[ends[column]]
        recall = positive / positives
        precision = np.divide(positive, predicted, out=np.zeros_like(positive), where=predicted > 0)
        result[column] = np.sum(np.diff(np.r_[0.0, recall]) * precision)
    return result


def _load_fits(
    test_dir: Path,
) -> tuple[pd.DataFrame, dict[tuple[int, str], np.ndarray], pd.DataFrame]:
    """Return one row per physical fit and one probability column per fit."""
    scores = pd.read_csv(test_dir / "test_metrics.csv", float_precision="round_trip")
    fits = scores.drop_duplicates(FIT_KEYS).reset_index(drop=True)
    keys = list(PREDICTION_COLUMNS[:-1])
    reference: dict[int, pd.DataFrame] = {}
    columns: dict[tuple[int, str], list[np.ndarray]] = {}
    for fit in fits.itertuples(index=False):
        predictions = pd.read_parquet(test_dir / fit.prediction_file).sort_values("SampleID")
        predictions = predictions.reset_index(drop=True)
        gap = int(fit.warning_gap_days)
        if gap not in reference:
            reference[gap] = predictions
        elif not predictions[keys].equals(reference[gap][keys]):
            raise ValueError("Every fit must score the same test rows in the same order.")
        columns.setdefault((gap, fit.model), []).append(predictions["Probability"].to_numpy())
    pairs = ["CustomerID", "TargetStart", "Label"]
    first = reference[fits["warning_gap_days"].iloc[0]]
    for gap, frame in reference.items():
        if not frame[pairs].equals(first[pairs]):
            raise ValueError("Warning gaps must share identical customer-target pairs.")
    probabilities = {key: np.column_stack(values) for key, values in columns.items()}
    return fits, probabilities, first


def bootstrap_comparisons(
    scores: pd.DataFrame,
    probabilities: dict[tuple[int, str], np.ndarray],
    metadata: pd.DataFrame,
    *,
    resamples: int = 2000,
    seed: int = 4776,
) -> pd.DataFrame:
    """Bootstrap customers to estimate uncertainty in AP contrasts on one test set.

    Each resample draws the test customers with replacement and keeps every target
    week of a drawn customer. This respects the correlation between a customer's
    overlapping 60-day labels. Model AP is averaged over fitted seeds, and the same
    customer draw is used for every model and warning gap so contrasts stay paired.
    """
    observed = summarize_average_precision(scores)
    gaps = sorted(int(gap) for gap in observed["warning_gap_days"].unique())
    models = list(observed["model"].unique())
    labels = metadata["Label"].to_numpy(dtype=np.int64)
    customers = pd.factorize(metadata["CustomerID"])[0]
    customer_count = int(customers.max()) + 1
    rng = np.random.default_rng(seed)

    orders = {
        key: [_sorted_column(column) for column in values.T]
        for key, values in probabilities.items()
    }

    point = {
        key: float(average_precision_columns(labels, values).mean())
        for key, values in probabilities.items()
    }

    # 1. Resample customers and collect mean AP over fits for every model and gap.
    draws = np.empty((resamples, len(gaps), len(models)))
    for resample in range(resamples):
        counts = np.bincount(
            rng.integers(customer_count, size=customer_count), minlength=customer_count
        )
        weights = counts[customers]
        for (gap, model), columns in orders.items():
            values = _weighted_ap(
                weights, labels, [order for order, _ in columns], [ends for _, ends in columns]
            )
            draws[resample, gaps.index(gap), models.index(model)] = np.nanmean(values)

    boot = pd.DataFrame(draws.reshape(resamples, -1), columns=pd.MultiIndex.from_product([gaps, models]))

    # 2. Contrast each model with the baselines and with its own gap-zero AP.
    rows = []
    for gap in gaps:
        for model in models:
            if model in BASELINES:
                continue
            for baseline in BASELINES:
                if (gap, baseline) not in boot.columns:
                    continue
                difference = boot[(gap, model)] - boot[(gap, baseline)]
                rows.append(
                    {
                        "comparison": f"ap_difference_vs_{baseline}",
                        "model": model,
                        "warning_gap_days": gap,
                        "reference": baseline,
                        "observed": point[(gap, model)] - point[(gap, baseline)],
                        "boot_mean_difference": difference.mean(),
                        "ci_low": difference.quantile(0.025),
                        "ci_high": difference.quantile(0.975),
                        "p_value": _two_sided_p(difference),
                    }
                )
            if (0, model) in boot.columns and gap != 0:
                difference = boot[(gap, model)] - boot[(0, model)]
                rows.append(
                    {
                        "comparison": "ap_change_vs_gap_zero",
                        "model": model,
                        "warning_gap_days": gap,
                        "reference": "gap_0",
                        "observed": point[(gap, model)] - point[(0, model)],
                        "boot_mean_difference": difference.mean(),
                        "ci_low": difference.quantile(0.025),
                        "ci_high": difference.quantile(0.975),
                        "p_value": _two_sided_p(difference),
                    }
                )
    table = pd.DataFrame(rows)
    table["resamples"] = resamples
    table["test_rows"] = len(metadata)
    table["test_customers"] = customer_count
    table["bootstrap_seed"] = seed
    return table


def _two_sided_p(difference: pd.Series) -> float:
    """Double the smaller tail probability of the bootstrap contrast, with a correction.

    The add-one correction keeps the result above zero when no resample crosses zero.
    """
    exceed = min(int((difference <= 0).sum()), int((difference >= 0).sum()))
    return float(min(1.0, 2 * (1 + exceed) / (len(difference) + 1)))


def write_significance_table(
    test_dir: Path = DEFAULT_TEST_DIR,
    destination: Path = DEFAULT_SIGNIFICANCE_TABLE,
    *,
    protocol: PrimaryProtocol | None = None,
    lock_file: Path | None = None,
    resamples: int = 2000,
    seed: int = 4776,
) -> Path:
    """Audit the frozen test run before bootstrapping and publishing AP contrasts."""
    if test_dir.name != "test":
        raise ValueError("Use the test subdirectory of the frozen primary experiment output.")

    # 1. Verify the frozen result slots, prediction files, sample metadata, and metrics.
    output_root = test_dir.parent
    lock = lock_file if lock_file is not None else output_root / FROZEN_VALIDATION_FILENAME
    primary = protocol if protocol is not None else load_primary_protocol()
    audit = audit_primary_test(primary, output_root, lock)
    fits, probabilities, metadata = _load_fits(test_dir)
    if len(fits) != audit.prediction_files or not fits["prediction_file"].is_unique:
        raise ValueError("Expected one unique prediction file per audited physical fit.")

    # 2. Bootstrap the verified predictions and replace the report after the write succeeds.
    table = bootstrap_comparisons(fits, probabilities, metadata, resamples=resamples, seed=seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".significance-report-", dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        table.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(destination)
    return destination
