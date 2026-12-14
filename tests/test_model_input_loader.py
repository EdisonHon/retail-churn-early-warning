"""Regression tests for model input alignment and temporal split diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.features.rfm_trend import BASELINE_FEATURES
from retail_churn.features.weekly import FEATURE_NAMES, SEQUENCE_LENGTH


@pytest.fixture
def input_config(tmp_path: Path) -> Path:
    """Write a tiny paired dataset with shuffled tables and both weekly variants."""
    gaps = [0, 7, 14, 30]
    rows = []
    for split, target_date, customers in (
        ("train", "2020-01-06", [101, 202]),
        ("purge_train_validation", "2020-02-03", [101]),
        ("validation", "2020-03-09", [101]),
        ("purge_validation_test", "2020-04-06", [101]),
        ("test", "2020-05-11", [101]),
    ):
        target = pd.Timestamp(target_date)
        for customer in customers:
            for gap in gaps:
                observation_end = target - pd.Timedelta(gap + 1, unit="D")
                rows.append(
                    {
                        "SampleID": len(rows),
                        "CustomerID": customer,
                        "WarningGapDays": gap,
                        "Split": split,
                        "Label": int(customer == 202),
                        "TargetStart": target,
                        "TargetEnd": target + pd.Timedelta(59, unit="D"),
                        "ObservationStart": observation_end - pd.Timedelta(89, unit="D"),
                        "ObservationEnd": observation_end,
                    }
                )

    sample_ids = np.arange(len(rows))
    metadata = tmp_path / "metadata.parquet"
    pd.DataFrame(rows).iloc[::-1].to_parquet(metadata, index=False)
    tabular = tmp_path / "tabular.parquet"
    features = pd.DataFrame({name: sample_ids + j for j, name in enumerate(BASELINE_FEATURES)})
    features.assign(SampleID=sample_ids, CustomerID=-1).sample(
        frac=1, random_state=4776
    ).to_parquet(tabular, index=False)

    weekly = tmp_path / "standard.npy"
    no_clipping = tmp_path / "no_clipping.npy"
    sequence_shape = (len(rows), SEQUENCE_LENGTH, len(FEATURE_NAMES))
    sequences = np.broadcast_to(sample_ids.astype(np.float32)[:, None, None], sequence_shape)
    np.save(weekly, sequences, allow_pickle=False)
    np.save(no_clipping, sequences + np.float32(100), allow_pickle=False)

    schema = tmp_path / "weekly_schema.json"
    schema.write_text(
        json.dumps(
            {
                "shape_order": ["sample", "relative_week", "feature"],
                "feature_names": list(FEATURE_NAMES),
                "sequence_length": SEQUENCE_LENGTH,
            }
        ),
        encoding="utf-8",
    )
    config = tmp_path / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paths": {
                    "weekly_metadata": str(metadata),
                    "baseline_features": str(tabular),
                    "weekly_schema": str(schema),
                    "weekly_preprocessed": str(weekly),
                    "weekly_no_clipping": str(no_clipping),
                },
                "temporal_framing": {
                    "observation_days": 90,
                    "primary_inactivity_horizon_days": 60,
                    "warning_gap_days": gaps,
                },
            }
        ),
        encoding="utf-8",
    )
    return config


@pytest.mark.parametrize(("variant", "offset"), [("standard", 0), ("no_clipping", 100)])
def test_select_aligns_inputs_by_sample_id(input_config: Path, variant: str, offset: int) -> None:
    inputs = ModelInputs(input_config, weekly_variant=variant)
    batch = inputs.select("train", warning_gap_days=14)

    assert batch.metadata["SampleID"].tolist() == [2, 6]
    assert batch.tabular.index.tolist() == [2, 6]
    assert tuple(batch.tabular.columns) == BASELINE_FEATURES
    assert batch.weekly.shape == (2, SEQUENCE_LENGTH, len(FEATURE_NAMES))
    np.testing.assert_array_equal(batch.tabular["recency_days"], [2, 6])
    np.testing.assert_array_equal(batch.weekly[:, 0, 0], [2 + offset, 6 + offset])
    np.testing.assert_array_equal(batch.labels, [0, 1])


def test_purge_is_excluded_and_label_availability_is_reported(input_config: Path) -> None:
    inputs = ModelInputs(input_config)
    assert inputs.split_counts().loc[30].to_dict() == {"train": 2, "validation": 1, "test": 1}
    with pytest.raises(ValueError, match="active split"):
        inputs.select("purge_train_validation", warning_gap_days=0)

    dates = inputs.label_availability()
    validation = dates.loc[dates["next_split"].eq("validation")].set_index("warning_gap_days")
    assert validation.loc[7, "previous_labels_available_on"] == pd.Timestamp("2020-03-06")
    assert validation.loc[7, "first_warning_date"] == pd.Timestamp("2020-03-02")
    assert validation["warning_weeks_before_labels_available"].to_dict() == {
        0: 0,
        7: 1,
        14: 1,
        30: 1,
    }


def test_loader_rejects_a_missing_rfm_sample_id(input_config: Path) -> None:
    tabular_path = input_config.parent / "tabular.parquet"
    table = pd.read_parquet(tabular_path)
    table.loc[table["SampleID"].ne(2)].to_parquet(tabular_path, index=False)

    with pytest.raises(ValueError, match="RFM features must have a unique SampleID"):
        ModelInputs(input_config)


def test_loader_rejects_inconsistent_labels_for_paired_gaps(input_config: Path) -> None:
    metadata_path = input_config.parent / "metadata.parquet"
    metadata = pd.read_parquet(metadata_path)
    metadata.loc[metadata["SampleID"].eq(2), "Label"] = 1
    metadata.to_parquet(metadata_path, index=False)

    with pytest.raises(ValueError, match="share one label"):
        ModelInputs(input_config)


def test_loader_rejects_a_weekly_array_with_a_missing_row(input_config: Path) -> None:
    weekly_path = input_config.parent / "standard.npy"
    weekly = np.load(weekly_path, allow_pickle=False)
    np.save(weekly_path, weekly[:-1], allow_pickle=False)

    with pytest.raises(ValueError, match="Weekly array shape"):
        ModelInputs(input_config)
