"""Fit the XGBoost baseline using the validation average precision curve."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
from xgboost.callback import EarlyStopping


def fit_xgboost(
    train_features: pd.DataFrame,
    train_labels: np.ndarray,
    validation_features: pd.DataFrame,
    validation_labels: np.ndarray,
    *,
    config: dict[str, Any],
    seed: int,
) -> XGBClassifier:
    """Fit on training rows and retain the trees from the best validation AP iteration."""
    # A callable metric defaults to minimization in XGBoost. AP needs maximization.
    stop = EarlyStopping(
        rounds=config["early_stopping_rounds"],
        data_name="validation_0",
        metric_name=average_precision_score.__name__,
        maximize=True,
        save_best=True,
    )
    model = XGBClassifier(
        objective="binary:logistic",
        tree_method="hist",
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        min_child_weight=config.get("min_child_weight", 1),
        learning_rate=config["learning_rate"],
        subsample=config["subsample"],
        colsample_bytree=config["colsample_bytree"],
        eval_metric=average_precision_score,
        disable_default_eval_metric=True,
        callbacks=[stop],
        random_state=seed,
        n_jobs=1,
    )
    return model.fit(
        train_features,
        train_labels,
        eval_set=[(validation_features, validation_labels)],
        verbose=False,
    )
