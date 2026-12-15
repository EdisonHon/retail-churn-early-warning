"""Verify fixed-width bin boundaries, exact counts, and the resulting calibration scores."""

import numpy as np
import pytest

from retail_churn.evaluation.calibration import score_calibration


def test_fixed_probability_bins_include_endpoints_and_account_for_empty_bins() -> None:
    outcomes = np.array([0, 1, 0, 1, 1, 0])
    probabilities = np.array([0, 0.09, 0.1, 0.3, 0.95, 1.0])
    metrics, bins = score_calibration(outcomes, probabilities)

    assert bins["sample_count"].tolist() == [2, 1, 0, 1, 0, 0, 0, 0, 0, 2]
    assert bins["positive_count"].tolist() == [1, 0, 0, 1, 0, 0, 0, 0, 0, 1]
    assert bins.loc[0, "mean_probability"] == pytest.approx(0.045)
    assert bins.loc[9, "observed_positive_rate"] == 0.5
    assert np.isnan(bins.loc[2, "observed_positive_rate"])
    assert metrics["ece"] == pytest.approx(2.66 / 6)
    assert metrics["brier_score"] == pytest.approx(2.3306 / 6)
    assert metrics["mean_probability_minus_prevalence"] == pytest.approx(2.44 / 6 - 0.5)
