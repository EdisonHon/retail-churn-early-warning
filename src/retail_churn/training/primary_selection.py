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

    scores = collect_screening_scores(protocol, output_root)
    return select_configurations_from_scores(protocol, scores)


ScreeningScores = dict[str, dict[int, dict[int, float]]]


def collect_screening_scores(
    protocol: PrimaryProtocol, output_root: Path, *, require_fit_artifacts: bool = True
) -> ScreeningScores:
    """Collect full-precision AP from validation records that match the screening grid."""
    candidates: ScreeningScores = {}
    for job in protocol.screening_runs():
        config, metrics = read_primary_validation(
            output_root / job.relative_path,
            protocol,
            model=job.model,
            gap=job.gap,
            fitted_seed=job.seed,
            require_fit_artifacts=require_fit_artifacts,
        )
        if config["model_config"] != job.model_config:
            raise ValueError(f"Wrong candidate configuration at {job.relative_path}.")
        scores = candidates.setdefault(job.model, {}).setdefault(job.candidate, {})
        scores[job.gap] = float(metrics["average_precision"])

    return candidates


def select_configurations_from_scores(
    protocol: PrimaryProtocol, scores: ScreeningScores
) -> dict[str, Any]:
    """Validate the complete score grid and apply the approved candidate tie rule."""
    if not isinstance(scores, dict) or set(scores) != set(protocol.model_candidates):
        raise ValueError("Screening scores must contain every model in the protocol.")
    selections = {}
    for model, configs in protocol.model_candidates.items():
        model_scores = scores[model]
        candidates = range(1, len(configs) + 1)
        if not isinstance(model_scores, dict) or set(model_scores) != set(candidates):
            raise ValueError(f"Screening scores must cover every candidate for {model}.")
        means = {}
        for candidate in candidates:
            gap_scores = model_scores[candidate]
            if (
                not isinstance(gap_scores, dict)
                or set(gap_scores) != set(protocol.gaps)
                or any(
                    type(ap) not in (int, float) or not 0 <= ap <= 1 for ap in gap_scores.values()
                )
            ):
                raise ValueError(f"Invalid screening scores for {model} candidate {candidate}.")
            means[candidate] = fmean(gap_scores[gap] for gap in protocol.gaps)
        # Tied means keep the first candidate in protocol order.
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
