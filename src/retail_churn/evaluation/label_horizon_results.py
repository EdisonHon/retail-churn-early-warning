"""Evaluate and summarize the frozen matched inactivity-horizon experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score

from retail_churn.data.label_horizons import HORIZONS, PAIR_KEYS
from retail_churn.evaluation.primary_results import AVERAGE_PRECISION, summarize_average_precision
from retail_churn.evaluation.primary_test import evaluate_frozen_primary, read_frozen_runs
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.label_horizon_validation import MIDPOINT_GAP, label_horizon_protocols
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_validation_lock import FROZEN_VALIDATION_FILENAME
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_HORIZON_TABLE = PROJECT_ROOT / "reports/tables/label_horizon_test_comparison.csv"
MODEL_GAP = ["model", "warning_gap_days"]
FIT_KEYS = [*MODEL_GAP, "fitted_seed"]


@dataclass(frozen=True)
class HorizonTestGroup:
    """Identify one of the two frozen test groups for an inactivity horizon."""

    horizon: int
    protocol: PrimaryProtocol
    output: Path

    @property
    def lock(self) -> Path:
        """Return the group's frozen checkpoints and thresholds."""
        return self.output / FROZEN_VALIDATION_FILENAME


def horizon_test_groups(
    primary: PrimaryProtocol, selection: dict[str, Any], inputs: Path, output: Path
) -> list[HorizonTestGroup]:
    """Load the two independently frozen groups for each of the three horizons."""
    endpoints = label_horizon_protocols(primary, selection, inputs)
    midpoint = label_horizon_protocols(primary, selection, inputs, gaps=(MIDPOINT_GAP,))
    groups = [
        HorizonTestGroup(horizon, protocols[horizon], root / f"horizon_{horizon}d")
        for horizon in HORIZONS
        for protocols, root in ((endpoints, output), (midpoint, output / f"gap_{MIDPOINT_GAP}d"))
    ]
    resolved = {group.output.resolve() for group in groups}
    if len(resolved) != len(groups) or any(
        not path.is_relative_to(output.resolve()) for path in resolved
    ):
        raise ValueError(
            "Each frozen group must have a distinct directory inside the horizon output root."
        )
    return groups


def score_label_horizon_tests(groups: list[HorizonTestGroup], *, device: str) -> list[Path]:
    """Check all six locks before scoring and reuse any previously audited test group."""
    for group in groups:
        read_frozen_runs(group.protocol, group.output, group.lock)

    directories = []
    for group in groups:
        test = group.output / "test"
        if test.exists():
            audit_primary_test(group.protocol, group.output, group.lock)
        else:
            evaluate_frozen_primary(group.protocol, group.output, group.lock, device=device)
        directories.append(test)
    return directories


def matched_primary_average_precision(matched: pd.DataFrame, primary: pd.DataFrame) -> float:
    """Score the original 60-day fit on the exact matched test samples and labels."""
    keys = [*PAIR_KEYS, "WarningGapDays"]
    expected = matched.set_index(keys, verify_integrity=True)["Label"]
    original = primary.set_index(keys, verify_integrity=True).loc[expected.index]
    pd.testing.assert_series_equal(original["Label"], expected, obj="matched primary test labels")
    return float(average_precision_score(expected, original["Probability"]))


def summarize_horizon_average_precision(fits: pd.DataFrame) -> pd.DataFrame:
    """Report physical seed means, test and validation ranks, and paired AP changes."""
    tables = []
    physical = fits.drop_duplicates(["inactivity_horizon_days", *FIT_KEYS])
    for horizon, scores in physical.groupby("inactivity_horizon_days", sort=True):
        ap = summarize_average_precision(scores)
        context = scores.groupby(MODEL_GAP).agg(
            validation_mean_ap=("validation_ap", "mean"),
            test_rows=("test_rows", "first"),
            test_positives=("test_positives", "first"),
            primary_mean_ap_on_matched_60d=("primary_ap_on_matched_60d", "mean"),
            mean_change_vs_primary_on_matched_60d=("change_vs_primary_on_matched_60d", "mean"),
        )
        ap = ap.join(context, on=MODEL_GAP, validate="one_to_one")
        ap.insert(0, "inactivity_horizon_days", horizon)
        ap["validation_ap_rank"] = (
            ap.groupby("warning_gap_days")["validation_mean_ap"]
            .rank(method="min", ascending=False)
            .astype(int)
        )
        ap["test_positive_rate"] = ap["test_positives"] / ap["test_rows"]
        tables.append(ap)
    return pd.concat(tables, ignore_index=True)


def write_label_horizon_summary(
    groups: list[HorizonTestGroup],
    primary: PrimaryProtocol,
    primary_output: Path,
    destination: Path = DEFAULT_HORIZON_TABLE,
) -> Path:
    """Audit exact test alignment, then save the aggregate horizon comparison."""
    primary_test = primary_output / "test"
    audit_primary_test(primary, primary_output, primary_output / FROZEN_VALIDATION_FILENAME)
    reference = (
        pd.read_csv(primary_test / "test_metrics.csv")
        .drop_duplicates(FIT_KEYS)
        .set_index(FIT_KEYS, verify_integrity=True)["prediction_file"]
    )

    # Check the same customer and target order across all horizons and gaps before aggregating.
    cohort = None
    labels_by_horizon = {}
    rows = []
    for group in groups:
        audit_primary_test(group.protocol, group.output, group.lock)
        runs = read_frozen_runs(group.protocol, group.output, group.lock)
        physical = {(run.model, run.gap, run.fitted_seed): run for run in runs}
        test = group.output / "test"
        metrics = pd.read_csv(test / "test_metrics.csv", float_precision="round_trip")
        for fit in metrics.drop_duplicates(FIT_KEYS).itertuples(index=False):
            key = (fit.model, fit.warning_gap_days, fit.fitted_seed)
            predicted = pd.read_parquet(test / fit.prediction_file)
            if cohort is None:
                cohort = predicted[PAIR_KEYS]
            pd.testing.assert_frame_equal(predicted[PAIR_KEYS], cohort, obj="matched test cohort")
            labels = labels_by_horizon.setdefault(group.horizon, predicted["Label"])
            pd.testing.assert_series_equal(
                predicted["Label"], labels, obj="same-horizon test labels"
            )

            validation_path = physical[key].checkpoint.with_name("validation_metrics.json")
            validation_ap = json.loads(validation_path.read_text(encoding="utf-8"))[
                AVERAGE_PRECISION
            ]
            primary_ap = None
            if group.horizon == 60:
                original = pd.read_parquet(primary_test / reference.loc[key])
                primary_ap = matched_primary_average_precision(predicted, original)
            rows.append(
                {
                    "inactivity_horizon_days": group.horizon,
                    "model": fit.model,
                    "warning_gap_days": fit.warning_gap_days,
                    "fitted_seed": fit.fitted_seed,
                    AVERAGE_PRECISION: fit.average_precision,
                    "validation_ap": validation_ap,
                    "test_rows": len(predicted),
                    "test_positives": int(predicted["Label"].sum()),
                    "primary_ap_on_matched_60d": primary_ap,
                    "change_vs_primary_on_matched_60d": (
                        fit.average_precision - primary_ap if primary_ap is not None else None
                    ),
                }
            )

    table = summarize_horizon_average_precision(pd.DataFrame(rows))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".label-horizon-summary-", dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        table.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(destination)
    return destination
