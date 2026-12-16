"""Compare expanded-cohort fits on all eligible and matched established test rows."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from retail_churn.data.expanded_cohort import COHORT_KEYS
from retail_churn.evaluation.metrics import PREDICTION_COLUMNS
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_EXPANDED_TABLE = PROJECT_ROOT / "reports/tables/expanded_cohort_test_comparison.csv"
EXPANDED_SIX_TABLE = DEFAULT_EXPANDED_TABLE.with_name(
    "expanded_cohort_test_comparison_six_models.csv"
)
FIT_KEYS = ["model", "warning_gap_days", "fitted_seed"]


def match_established_test_rows(
    primary_predictions: pd.DataFrame, expanded_predictions: pd.DataFrame
) -> pd.DataFrame:
    """Return expanded probabilities in the original established test order and verify labels."""
    keys = list(COHORT_KEYS)
    metadata = list(PREDICTION_COLUMNS[:-1])
    expanded_values = expanded_predictions[[*keys, "Label", "Probability"]].rename(
        columns={"Label": "expanded_label"}
    )
    matched = primary_predictions[metadata].merge(
        expanded_values, on=keys, how="left", validate="one_to_one", sort=False
    )
    if matched[["expanded_label", "Probability"]].isna().any().any() or not np.array_equal(
        matched["Label"], matched["expanded_label"]
    ):
        raise ValueError(
            "Every established test sample must match an expanded prediction and label."
        )
    pd.testing.assert_frame_equal(
        matched[metadata], primary_predictions[metadata].reset_index(drop=True)
    )
    return matched[list(PREDICTION_COLUMNS)]


def compare_expanded_cohort(primary_test_dir: Path, expanded_test_dir: Path) -> pd.DataFrame:
    """Pair physical fits and calculate test AP on the same established samples."""
    primary_scores = pd.read_csv(
        primary_test_dir / "test_metrics.csv", float_precision="round_trip"
    ).drop_duplicates(FIT_KEYS)
    expanded_scores = pd.read_csv(
        expanded_test_dir / "test_metrics.csv", float_precision="round_trip"
    ).drop_duplicates(FIT_KEYS)
    primary_scores = primary_scores.loc[primary_scores["model"].isin(expanded_scores["model"])]
    fits = primary_scores.merge(
        expanded_scores,
        on=FIT_KEYS,
        validate="one_to_one",
        how="outer",
        suffixes=("_primary", "_expanded"),
        indicator=True,
    )
    if fits.empty or not fits["_merge"].eq("both").all():
        raise ValueError(
            "Every expanded-cohort fit must have a primary fit on the same fitted seed."
        )

    # 1. Select the exact established test customers and anchors from the expanded predictions.
    rows = []
    for fit in fits.itertuples(index=False):
        primary_predictions = pd.read_parquet(primary_test_dir / fit.prediction_file_primary)
        expanded_predictions = pd.read_parquet(expanded_test_dir / fit.prediction_file_expanded)
        matched = match_established_test_rows(primary_predictions, expanded_predictions)
        matched_ap = average_precision_score(matched["Label"], matched["Probability"])
        rows.append(
            {
                "model": fit.model,
                "warning_gap_days": fit.warning_gap_days,
                "fitted_seed": fit.fitted_seed,
                "expanded_test_rows": len(expanded_predictions),
                "expanded_test_positives": int(expanded_predictions["Label"].sum()),
                "matched_test_rows": len(matched),
                "matched_test_positives": int(matched["Label"].sum()),
                "expanded_test_ap": fit.average_precision_expanded,
                "primary_fit_ap_on_matched": fit.average_precision_primary,
                "expanded_fit_ap_on_matched": matched_ap,
                "paired_ap_change_on_matched": matched_ap - fit.average_precision_primary,
            }
        )

    # 2. Give each physical seed equal weight and report prevalence for both test populations.
    summary = (
        pd.DataFrame(rows)
        .groupby(["model", "warning_gap_days"], sort=False)
        .agg(
            fitted_runs=("fitted_seed", "size"),
            expanded_test_rows=("expanded_test_rows", "first"),
            expanded_test_positives=("expanded_test_positives", "first"),
            expanded_mean_ap=("expanded_test_ap", "mean"),
            expanded_ap_seed_sd=("expanded_test_ap", "std"),
            matched_test_rows=("matched_test_rows", "first"),
            matched_test_positives=("matched_test_positives", "first"),
            primary_fit_mean_ap_on_matched=("primary_fit_ap_on_matched", "mean"),
            primary_fit_ap_seed_sd_on_matched=("primary_fit_ap_on_matched", "std"),
            expanded_fit_mean_ap_on_matched=("expanded_fit_ap_on_matched", "mean"),
            expanded_fit_ap_seed_sd_on_matched=("expanded_fit_ap_on_matched", "std"),
            mean_paired_ap_change_on_matched=("paired_ap_change_on_matched", "mean"),
            paired_ap_change_seed_sd_on_matched=("paired_ap_change_on_matched", "std"),
        )
    )
    summary["expanded_test_positive_rate"] = (
        summary["expanded_test_positives"] / summary["expanded_test_rows"]
    )
    summary["matched_test_positive_rate"] = (
        summary["matched_test_positives"] / summary["matched_test_rows"]
    )
    return summary.reset_index().sort_values(["warning_gap_days", "model"], ignore_index=True)


def write_expanded_cohort_comparison(
    primary: PrimaryProtocol,
    primary_output: Path,
    expanded: PrimaryProtocol,
    expanded_output: Path,
    destination: Path = DEFAULT_EXPANDED_TABLE,
) -> Path:
    """Audit both held-out runs and publish aggregate prevalence and matched AP comparisons."""
    if primary_output.resolve() == expanded_output.resolve():
        raise ValueError(
            "The established and expanded evaluations must use different output directories."
        )
    audit_primary_test(primary, primary_output, primary_output / FROZEN_VALIDATION_FILENAME)
    audit_primary_test(expanded, expanded_output, expanded_output / FROZEN_VALIDATION_FILENAME)
    comparison = compare_expanded_cohort(primary_output / "test", expanded_output / "test")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".expanded-cohort-summary-", dir=destination.parent
    ) as temporary_dir:
        staged = Path(temporary_dir) / destination.name
        comparison.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(destination)
    return destination
