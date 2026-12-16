"""Verify expanded-cohort eligibility, fit counts, and paired AP on established samples."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from retail_churn.data.expanded_cohort import build_expanded_metadata
from retail_churn.evaluation.expanded_cohort_results import (
    compare_expanded_cohort,
    match_established_test_rows,
)
from retail_churn.training import expanded_cohort
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_selection import DEFAULT_SELECTION


def test_expanded_eligibility_preserves_established_rows_and_primary_weeks() -> None:
    records = []
    for start in pd.to_datetime(["2011-01-03", "2011-05-02"]):
        for customer, days in ((20, 2), (10, 1), (5, 0)):
            for gap in (0, 30):
                observation_end = start - pd.Timedelta(gap + 1, unit="D")
                records.append(
                    {
                        "CustomerID": customer,
                        "TargetStart": start,
                        "TargetEnd": start + pd.Timedelta(59, unit="D"),
                        "WarningGapDays": gap,
                        "ObservationStart": observation_end - pd.Timedelta(89, unit="D"),
                        "ObservationEnd": observation_end,
                        "Label": int(customer == 10),
                        "PrimaryCohort": days >= 2,
                        "EligibilityPurchaseDays": days,
                    }
                )
    frame = pd.DataFrame(records)
    primary = frame.loc[frame["PrimaryCohort"]].reset_index(drop=True)
    primary["Split"] = ["train", "train", "test", "test"]
    primary["SampleID"] = primary.index

    expanded = build_expanded_metadata(frame, primary, 1)
    assert expanded["SampleID"].tolist() == list(range(8))
    assert set(expanded["CustomerID"]) == {10, 20}
    assert expanded.groupby("Split").size().to_dict() == {"test": 4, "train": 4}
    assert set(expanded.loc[expanded["PrimaryCohort"], "SampleID"]) == {2, 3, 6, 7}

    changed = frame.copy()
    changed.loc[changed["PrimaryCohort"], "Label"] = 1
    with pytest.raises(AssertionError, match="established cohort overlap"):
        build_expanded_metadata(changed, primary, 1)


@pytest.mark.parametrize("model_set, expected_count", [("four", 40), ("six", 64)])
def test_expanded_protocol_uses_the_locked_choices_and_expected_fit_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_set: str, expected_count: int
) -> None:
    primary = load_primary_protocol()
    selected = yaml.safe_load(DEFAULT_SELECTION.read_text(encoding="utf-8"))
    receipt = {
        "data_config_sha256": "expanded-data",
        "split_counts_per_gap": {
            split: dict(expected, rows=expected["rows"] + 1, positives=1)
            for split, expected in primary.splits.items()
        },
    }
    monkeypatch.setattr(expanded_cohort, "read_expanded_dataset", lambda *_args: ({}, receipt))
    if model_set == "four":
        protocol = expanded_cohort.expanded_cohort_protocol(primary, selected, tmp_path)
    else:
        protocol = expanded_cohort.expanded_cohort_protocol(
            primary, selected, tmp_path, models=expanded_cohort.EXPANDED_SIX_MODELS
        )
    jobs = expanded_cohort.expanded_cohort_runs(protocol)
    assert len(jobs) == len({job.relative_path for job in jobs}) == expected_count
    assert protocol.gaps == primary.gaps and protocol.seeds == primary.seeds
    assert protocol.fingerprint != primary.fingerprint
    expected_models = {"logistic_regression", "xgboost", "lstm", "attention_lstm"}
    if model_set == "six":
        expected_models.update(("gru", "cnn_lstm"))
    assert {job.model for job in jobs} == expected_models
    assert {job.seed for job in jobs if job.model == "logistic_regression"} == {4776}
    assert all(job.model_config == selected["models"][job.model]["model_config"] for job in jobs)


def test_test_comparison_matches_established_keys_and_counts_one_logistic_fit(
    tmp_path: Path,
) -> None:
    target = pd.Timestamp("2011-08-01")
    primary = pd.DataFrame(
        {
            "SampleID": [0, 1, 2],
            "CustomerID": [11, 22, 33],
            "TargetStart": target,
            "WarningGapDays": 0,
            "Split": "test",
            "Label": [1, 0, 1],
            "Probability": [0.9, 0.8, 0.7],
        }
    )
    expanded = pd.DataFrame(
        {
            "SampleID": [100, 101, 102, 103],
            "CustomerID": [33, 44, 22, 11],
            "TargetStart": target,
            "WarningGapDays": 0,
            "Split": "test",
            "Label": [1, 1, 0, 1],
            "Probability": [0.3, 0.99, 0.9, 0.4],
        }
    )
    matched = match_established_test_rows(primary, expanded)
    assert matched["SampleID"].tolist() == [0, 1, 2]
    assert matched["Probability"].tolist() == [0.4, 0.9, 0.3]
    changed = expanded.copy()
    changed.loc[changed["CustomerID"].eq(22), "Label"] = 1
    with pytest.raises(ValueError, match="expanded prediction and label"):
        match_established_test_rows(primary, changed)

    before_dir, after_dir = tmp_path / "primary", tmp_path / "expanded"
    for directory, predictions, ap in (
        (before_dir, primary, 5 / 6),
        (after_dir, expanded, (1 + 2 / 3 + 3 / 4) / 3),
    ):
        directory.mkdir()
        predictions.to_parquet(directory / "predictions.parquet", index=False)
        pd.DataFrame(
            {
                "model": "logistic_regression",
                "warning_gap_days": 0,
                "seed": [4776, 4777, 4778],
                "fitted_seed": 4776,
                "prediction_file": "predictions.parquet",
                "average_precision": ap,
            }
        ).to_csv(directory / "test_metrics.csv", index=False)

    result = compare_expanded_cohort(before_dir, after_dir).iloc[0]
    assert result["fitted_runs"] == 1
    assert result["expanded_test_positive_rate"] == 3 / 4
    assert result["matched_test_positive_rate"] == 2 / 3
    assert result["expanded_fit_mean_ap_on_matched"] == pytest.approx(7 / 12)
    assert result["mean_paired_ap_change_on_matched"] == pytest.approx(-1 / 4)
    assert pd.isna(result["paired_ap_change_seed_sd_on_matched"])
