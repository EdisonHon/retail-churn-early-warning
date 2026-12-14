"""Fit the regularized logistic regression baseline on the training RFM features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def fit_logistic_regression(
    features: pd.DataFrame, labels: np.ndarray, *, config: dict[str, Any]
) -> Pipeline:
    """Fit training-only standardization and an L2 logistic model using the YAML class weights."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=config["C"],
                    max_iter=config["max_iter"],
                    class_weight=config["class_weight"],
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return model.fit(features, labels)
