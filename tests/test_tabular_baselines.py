"""Check training-only scaling and validation AP model selection."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score

from retail_churn.models.logistic_regression import fit_logistic_regression
from retail_churn.utils.paths import PROJECT_ROOT


def model_config(filename: str) -> dict:
    """Read the original baseline settings from the project configuration."""
    path = Path(PROJECT_ROOT, "configs/models", filename)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_logistic_baseline_uses_balanced_weights_and_training_scaling() -> None:
    train = pd.DataFrame({"recency": np.arange(12), "frequency": np.arange(12)[::-1]})
    labels = np.array([0] * 8 + [1] * 4)
    validation = pd.DataFrame({"recency": [-12, 20], "frequency": [23, -9]})
    config = model_config("logistic_regression.yaml")

    model = fit_logistic_regression(train, labels, config=config)
    predictions = model.predict_proba(validation)[:, 1]

    assert model.named_steps["classifier"].class_weight == "balanced"
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, train.mean())
    assert 0 < predictions[0] < predictions[1] < 1


def test_xgboost_saves_the_iteration_with_the_best_exact_validation_ap() -> None:
    pytest.importorskip("xgboost")
    from retail_churn.models.xgboost import fit_xgboost

    rng = np.random.default_rng(4776)
    features = pd.DataFrame(rng.normal(size=(180, 3)), columns=["a", "b", "c"])
    labels = features.a + 0.6 * features.b - 0.4 * features.c + rng.normal(0, 0.6, 180) > 0
    labels = labels.to_numpy(dtype=np.int8)
    config = model_config("xgboost.yaml") | {"n_estimators": 35, "early_stopping_rounds": 5}

    model = fit_xgboost(
        features.iloc[:120],
        labels[:120],
        features.iloc[120:],
        labels[120:],
        config=config,
        seed=4776,
    )

    ap_history = model.evals_result()["validation_0"]["average_precision_score"]
    scores = model.predict_proba(features.iloc[120:])[:, 1]
    assert len(set(ap_history)) > 1
    assert model.best_score == max(ap_history)
    assert model.best_iteration == int(np.argmax(ap_history))
    assert model.get_booster().num_boosted_rounds() == model.best_iteration + 1
    assert average_precision_score(labels[120:], scores) == pytest.approx(max(ap_history), abs=1e-6)
