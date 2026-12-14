"""Compare the matched no-clipping test outcomes with the frozen primary results."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from retail_churn.evaluation.primary_results import summarize_primary_metrics
from retail_churn.evaluation.primary_test_audit import SLOT_COLUMNS, audit_primary_test
from retail_churn.training.no_clipping import NO_CLIPPING
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import BASELINE_MODELS
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_NO_CLIPPING_TABLE = PROJECT_ROOT / "reports/tables/no_clipping_test_comparison.csv"


def compare_no_clipping(
    primary_scores: pd.DataFrame, no_clipping_scores: pd.DataFrame
) -> pd.DataFrame:
    """Summarize paired changes and recompute ranks against the original tabular baselines."""
    models = no_clipping_scores["model"].unique()
    if len(models) == 0 or set(models).intersection(BASELINE_MODELS):
        raise ValueError("The no-clipping scores must contain sequence fits.")

    # 1. Pair the two variants before computing any mean changes or seed variability.
    metrics = [*SLOT_COLUMNS, "fitted_seed", "average_precision", "brier_score"]
    primary_sequence = primary_scores.loc[primary_scores["model"].isin(models), metrics]
    paired = primary_sequence.merge(
        no_clipping_scores[metrics],
        on=list(SLOT_COLUMNS),
        how="outer",
        validate="one_to_one",
        suffixes=("_primary", "_no_clipping"),
        indicator=True,
    )
    if (
        not paired["_merge"].eq("both").all()
        or not paired["fitted_seed_primary"].eq(paired["seed"]).all()
        or not paired["fitted_seed_no_clipping"].eq(paired["seed"]).all()
    ):
        raise ValueError(
            "Each no-clipping sequence fit must match exactly one primary reporting seed."
        )
    paired["ap_change"] = (
        paired["average_precision_no_clipping"] - paired["average_precision_primary"]
    )
    paired["brier_change"] = paired["brier_score_no_clipping"] - paired["brier_score_primary"]
    groups = ["model", "warning_gap_days"]
    comparison = paired.groupby(groups, sort=False).agg(
        paired_fits=("seed", "size"),
        primary_mean_ap=("average_precision_primary", "mean"),
        no_clipping_mean_ap=("average_precision_no_clipping", "mean"),
        mean_paired_ap_change=("ap_change", "mean"),
        paired_ap_change_sd=("ap_change", "std"),
        primary_mean_brier=("brier_score_primary", "mean"),
        no_clipping_mean_brier=("brier_score_no_clipping", "mean"),
        mean_paired_brier_change=("brier_change", "mean"),
        paired_brier_change_sd=("brier_change", "std"),
    )

    # 2. Keep the same fitted tabular runs in both sets of model rankings.
    baselines = primary_scores.loc[primary_scores["model"].isin(BASELINE_MODELS)]
    primary_ap, _ = summarize_primary_metrics(primary_scores)
    variant_ap, _ = summarize_primary_metrics(pd.concat([baselines, no_clipping_scores]))
    primary_index = primary_ap.set_index(groups)
    variant_index = variant_ap.set_index(groups)
    comparison["primary_ap_rank"] = primary_index["ap_rank"]
    comparison["no_clipping_ap_rank"] = variant_index["ap_rank"]
    for name in BASELINE_MODELS:
        comparison[f"no_clipping_ap_difference_vs_{name}"] = variant_index[
            f"ap_difference_vs_{name}"
        ]
    return comparison.reset_index().sort_values(
        ["warning_gap_days", "no_clipping_ap_rank", "model"], ignore_index=True
    )


def write_no_clipping_comparison(
    primary: PrimaryProtocol,
    primary_output: Path,
    variant: PrimaryProtocol,
    variant_output: Path,
    destination: Path = DEFAULT_NO_CLIPPING_TABLE,
) -> Path:
    """Audit both saved tests and publish the aggregate paired comparison."""
    if primary.weekly_variant != "standard" or variant.weekly_variant != NO_CLIPPING:
        raise ValueError("Expected the standard and no-clipping result arms.")
    if primary_output.resolve() == variant_output.resolve():
        raise ValueError("The standard and no-clipping input directories must differ.")

    audit_primary_test(primary, primary_output, primary_output / FROZEN_VALIDATION_FILENAME)
    audit_primary_test(variant, variant_output, variant_output / FROZEN_VALIDATION_FILENAME)
    primary_scores = pd.read_csv(
        primary_output / "test/test_metrics.csv", float_precision="round_trip"
    )
    no_clipping_scores = pd.read_csv(
        variant_output / "test/test_metrics.csv", float_precision="round_trip"
    )
    comparison = compare_no_clipping(primary_scores, no_clipping_scores)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix=".no-clipping-summary-", dir=destination.parent
    ) as temporary_dir:
        staged = Path(temporary_dir) / destination.name
        comparison.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(destination)
    return destination
