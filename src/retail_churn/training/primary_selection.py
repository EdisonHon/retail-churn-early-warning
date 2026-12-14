"""Lock one configuration per model using complete validation screening."""

from __future__ import annotations

from pathlib import Path
from statistics import fmean
from typing import Any

import yaml

from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import read_primary_validation, screening_status
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_SELECTION = PROJECT_ROOT / "configs/primary_selected.yaml"


def select_primary_configurations(protocol: PrimaryProtocol, output_root: Path) -> dict[str, Any]:
    """Rank each model's candidates by its equally weighted mean AP across gaps."""
    jobs = protocol.screening_runs()
    status = screening_status(protocol, jobs, output_root)
    if status["pending"] or status["conflict"]:
        raise ValueError(
            "Configuration selection requires complete screening "
            f"({len(status['pending'])} pending, {len(status['conflict'])} conflicting)."
        )

    # 1. Collect the full-precision validation AP for every candidate and gap.
    candidates: dict[str, dict[int, dict[int, float]]] = {}
    for job in jobs:
        _, metrics = read_primary_validation(
            output_root / job.relative_path,
            protocol,
            model=job.model,
            gap=job.gap,
            fitted_seed=job.seed,
        )
        scores = candidates.setdefault(job.model, {}).setdefault(job.candidate, {})
        scores[job.gap] = float(metrics["average_precision"])

    # 2. Resolve equal means in favor of the first candidate in the approved order.
    selections = {}
    for model, model_scores in candidates.items():
        means = {candidate: fmean(scores.values()) for candidate, scores in model_scores.items()}
        best_candidate = max(means, key=means.__getitem__)
        selections[model] = {
            "candidate": best_candidate,
            "mean_validation_average_precision": means[best_candidate],
            "validation_average_precision_by_gap": model_scores[best_candidate],
            "model_config": protocol.model_candidates[model][best_candidate - 1],
        }

    return {
        "primary_protocol": protocol.fingerprint,
        "selection_metric": "mean_validation_average_precision",
        "screening_seed": protocol.screening_seed,
        "warning_gap_days": list(protocol.gaps),
        "models": selections,
    }


def write_primary_selection(selection: dict[str, Any], path: Path) -> None:
    """Write a single configuration lock and preserve any different existing selection."""
    text = "# Configuration lock from complete validation screening.\n"
    text += yaml.safe_dump(selection, sort_keys=False)
    try:
        with path.open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(
                f"A different primary configuration lock exists at {path}."
            ) from None
