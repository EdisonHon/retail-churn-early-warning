"""Run a single tabular baseline fit and validation pass."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import yaml

from retail_churn.data.model_inputs import ModelInputs
from retail_churn.evaluation.metrics import (
    evaluate_predictions,
    make_predictions,
    select_validation_threshold,
)
from retail_churn.models.logistic_regression import fit_logistic_regression
from retail_churn.training.validation_artifacts import (
    stage_validation_run,
    write_validation_artifacts,
)
from retail_churn.utils.paths import PROJECT_ROOT

BASELINE_MODELS = ("logistic_regression", "xgboost")
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs/experiments/baseline_validation"


def run_baseline_validation(
    model_name: str,
    warning_gap_days: int,
    *,
    data_config_path: Path | None = None,
    seed: int | None = None,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    model_config: dict | None = None,
    inputs: ModelInputs | None = None,
    primary_protocol: str | None = None,
) -> Path:
    """Fit on the selected training split and save the matching validation artifacts."""
    if model_name not in BASELINE_MODELS:
        raise ValueError(f"Unknown tabular baseline: {model_name!r}.")

    config_root = PROJECT_ROOT / "configs"
    data_config_path = data_config_path or config_root / "data.yaml"
    if seed is None:
        experiment = yaml.safe_load((config_root / "experiment.yaml").read_text(encoding="utf-8"))
        seed = int(experiment["seed"])
    model_config_path = config_root / "models" / f"{model_name}.yaml"
    if model_config is None:
        model_config = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    destination = output_root / model_name / f"gap_{warning_gap_days}d" / f"seed_{seed}"
    if destination.exists():
        raise FileExistsError(f"A baseline validation run already exists at {destination}.")

    # 1. Load the same training and validation samples for either tabular baseline.
    if inputs is None:
        inputs = ModelInputs(data_config_path)
    training = inputs.select("train", warning_gap_days)
    validation = inputs.select("validation", warning_gap_days)

    # 2. Fit the model and select the decision cutoff using validation predictions.
    versions = {"scikit-learn": version("scikit-learn")}
    best_boosting_rounds = None
    if model_name == "logistic_regression":
        model = fit_logistic_regression(training.tabular, training.labels, config=model_config)
    else:
        from retail_churn.models.xgboost import fit_xgboost

        model = fit_xgboost(
            training.tabular,
            training.labels,
            validation.tabular,
            validation.labels,
            config=model_config,
            seed=seed,
        )
        best_boosting_rounds = model.best_iteration + 1
        versions["xgboost"] = version("xgboost")
    probabilities = model.predict_proba(validation.tabular)[:, 1]
    predictions = make_predictions(validation.metadata, probabilities)
    threshold = select_validation_threshold(predictions)
    metrics = evaluate_predictions(predictions, threshold)

    # 3. Publish one complete run directory after all artifacts have been written.
    run_config = {
        "model": model_name,
        "warning_gap_days": warning_gap_days,
        "seed": seed,
        "data_config": data_config_path.as_posix(),
        "model_config": model_config,
        "feature_names": list(training.tabular.columns),
        "training_rows": len(training.labels),
        "validation_rows": len(validation.labels),
        "best_boosting_rounds": best_boosting_rounds,
        "library_versions": versions,
    }
    if primary_protocol is not None:
        run_config["primary_protocol"] = primary_protocol
    with stage_validation_run(destination) as staging:
        if primary_protocol is not None:
            if model_name == "logistic_regression":
                import joblib

                joblib.dump(model, staging / "best_model.joblib")
            else:
                model.save_model(staging / "best_model.ubj")
        write_validation_artifacts(
            staging,
            predictions=predictions,
            threshold=threshold,
            metrics=metrics,
            run_config=run_config,
        )
    return destination
