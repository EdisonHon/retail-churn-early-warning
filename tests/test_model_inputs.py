import numpy as np
import pandas as pd

from retail_churn.data.prepare import LINE_KEYS, remove_sheet_overlap
from retail_churn.features.preprocessing import preprocess_weekly
from retail_churn.features.rfm_trend import build_baseline_features
from retail_churn.features.weekly import FEATURE_NAMES


def test_cross_sheet_overlap_preserves_within_sheet_multiplicity() -> None:
    row = dict(zip(LINE_KEYS, [1, "invoice", "sku", None, 2, pd.Timestamp("2020-01-01"),
                               3.0, "UK"], strict=True))
    data = pd.DataFrame([{**row, "SourceSheet": sheet} for sheet in ["A", "A", "B"]])
    result = remove_sheet_overlap(data)
    assert result.index.tolist() == [0, 1]


def test_baseline_30_day_edges_and_tenure_use_only_available_history() -> None:
    end = pd.Timestamp("2020-04-01")
    dates = [end - pd.Timedelta(days, unit="D") for days in (0, 29, 30, 59, 60, 100, -1)]
    events = pd.DataFrame({
        "CustomerID": [1] * 7 + [2],
        "PurchaseDate": dates + [dates[-1]],
        "IsValidPurchase": [True] * 8,
        "Invoice": list("abcdefgh"),
        "PurchaseRevenue": [10, 20, 5, 6, 100, 200, 1000, 2000],
    })
    metadata = pd.DataFrame({
        "SampleID": [0, 1],
        "CustomerID": [1, 2],
        "ObservationStart": [end - pd.Timedelta(89, unit="D")] * 2,
        "ObservationEnd": [end] * 2,
    })
    weekly = np.zeros((2, 13, len(FEATURE_NAMES)))
    weekly[0, -1, 0] = 1
    weekly[0, -1, 4] = 10
    result = build_baseline_features(metadata, events, weekly)
    assert result["monetary_change_last_30_days"].tolist() == [19, 0]
    assert result["frequency_change_last_30_days"].tolist() == [0, 0]
    assert result["observed_tenure_days"].tolist() == [100, 0]
    assert result["average_order_value"].tolist() == [10, 0]


def test_preprocessing_fit_is_independent_of_other_splits_and_gaps() -> None:
    weekly = np.zeros((6, 13, len(FEATURE_NAMES)), dtype=np.float32)
    weekly[0, :, 0] = np.arange(13)
    weekly[3, :, 0] = np.arange(13) * 2
    weekly[[1, 2, 4, 5], :, 0] = 1000
    metadata = pd.DataFrame({
        "SampleID": range(6),
        "WarningGapDays": [0, 0, 0, 7, 7, 7],
        "Split": ["train", "validation", "purge_train_validation", "train", "test", "test"],
    })
    config = {
        "fit_on_split": "train",
        "scale_features": "all",
        "clip_quantile": 0.999,
        "clip_features": [FEATURE_NAMES[0]],
        "log1p_features": [FEATURE_NAMES[0]],
    }
    clipped, params = preprocess_weekly(weekly, metadata, config, clip=True)
    unclipped, _ = preprocess_weekly(weekly, metadata, config, clip=False)
    weekly[[1, 2, 4, 5]] *= 2
    _, new_params = preprocess_weekly(weekly, metadata, config, clip=True)
    assert params == new_params
    assert params["7"]["clip_upper"][FEATURE_NAMES[0]] == (
        2 * params["0"]["clip_upper"][FEATURE_NAMES[0]]
    )
    np.testing.assert_allclose(clipped[[0, 3], :, 0].mean(axis=1), 0, atol=1e-7)
    assert np.all(unclipped[1, :, 0] > clipped[1, :, 0])
