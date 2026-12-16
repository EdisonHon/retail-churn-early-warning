"""Repeat the hyperparameter search on the expanded cohort with the primary grid."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import yaml

from retail_churn.data.expanded_cohort import DEFAULT_EXPANDED_INPUTS, read_expanded_dataset
from retail_churn.evaluation.primary_test import evaluate_frozen_primary
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_final_validation import (
    FinalValidationRun,
    locked_model_runs,
    run_final_validation,
)
from retail_churn.training.primary_protocol import PrimaryProtocol
from retail_churn.training.primary_screening import run_primary_screening
from retail_churn.training.primary_selection import (
    ScreeningScores,
    collect_screening_scores,
    select_configurations_from_scores,
    write_primary_selection,
)
from retail_churn.training.primary_validation_lock import (
    FROZEN_VALIDATION_FILENAME,
    freeze_validation_runs,
)
from retail_churn.utils.paths import PROJECT_ROOT

DEFAULT_SEARCH_OUTPUT = PROJECT_ROOT / "outputs/experiments/robustness/expanded_cohort_search"
DEFAULT_SEARCH_TABLE = PROJECT_ROOT / "reports/tables/expanded_cohort_hyperparameter_search.csv"
SELECTION_FILENAME = "searched_selection.yaml"
SCREENING_SUMMARY_FILENAME = "screening_scores.yaml"
FIT_KEYS = ["model", "warning_gap_days"]


def expanded_search_protocol(
    primary: PrimaryProtocol, inputs_root: Path = DEFAULT_EXPANDED_INPUTS
) -> PrimaryProtocol:
    """Use the complete primary candidate grid on the expanded-cohort split."""
    _, receipt = read_expanded_dataset(primary, inputs_root)
    counts = receipt["split_counts_per_gap"]
    if set(counts) != set(primary.splits) or any(
        counts[split]["weeks"] != expected["weeks"] for split, expected in primary.splits.items()
    ):
        raise ValueError("Expanded cohort must retain the primary target weeks.")
    return replace(
        primary,
        data_config=inputs_root / "data.yaml",
        data_config_hash=receipt["data_config_sha256"],
        splits=counts,
    )


def _read_screening_scores(
    search: PrimaryProtocol, output_root: Path, summary: Path
) -> ScreeningScores:
    """Read a portable summary or the original screening validation records."""
    if summary.is_file():
        receipt = yaml.safe_load(summary.read_text(encoding="utf-8"))
        if (
            not isinstance(receipt, dict)
            or receipt.get("primary_protocol") != search.fingerprint
            or receipt.get("screening_seed") != search.screening_seed
        ):
            raise ValueError("Screening summary does not match the expanded search protocol.")
        scores = receipt.get("validation_average_precision")
        if not isinstance(scores, dict):
            raise ValueError("Screening summary must contain validation AP scores.")
        return scores
    try:
        return collect_screening_scores(search, output_root, require_fit_artifacts=False)
    except FileNotFoundError as error:
        raise ValueError(
            f"Original screening scores are missing. Provide {summary} "
            "or the run_config.json and validation_metrics.json files for all screening fits."
        ) from error


def _write_screening_summary(
    search: PrimaryProtocol, scores: ScreeningScores, summary: Path
) -> Path:
    """Save the original full-precision validation scores with their protocol and seed."""
    receipt = {
        "primary_protocol": search.fingerprint,
        "screening_seed": search.screening_seed,
        "validation_average_precision": scores,
    }
    content = yaml.safe_dump(receipt, sort_keys=False)
    summary.parent.mkdir(parents=True, exist_ok=True)
    try:
        with summary.open("x", encoding="utf-8") as handle:
            handle.write(content)
    except FileExistsError:
        if yaml.safe_load(summary.read_text(encoding="utf-8")) != receipt:
            raise FileExistsError(f"A different screening summary exists at {summary}.") from None
    return summary


def _changed_models(
    search: PrimaryProtocol, selection: dict[str, Any], locked_selection: dict[str, Any]
) -> list[str]:
    """List the models whose selected configurations require separate test results."""
    return [
        model
        for model in search.model_candidates
        if selection["models"][model]["model_config"]
        != locked_selection["models"][model]["model_config"]
    ]


def locked_candidate(protocol: PrimaryProtocol, model: str, model_config: dict[str, Any]) -> int:
    """Return the grid position of a locked configuration, counting from one."""
    matches = [
        index
        for index, candidate in enumerate(protocol.model_candidates[model], start=1)
        if candidate == model_config
    ]
    if len(matches) != 1:
        raise ValueError(f"The locked {model} configuration is not one grid candidate.")
    return matches[0]


def searched_protocol(
    search: PrimaryProtocol, selection: dict[str, Any], models: list[str]
) -> PrimaryProtocol:
    """Keep the searched winner of each listed model and drop every other model."""
    return replace(
        search,
        model_candidates={model: [selection["models"][model]["model_config"]] for model in models},
    )


def refit_runs(protocol: PrimaryProtocol) -> list[FinalValidationRun]:
    """Fit every reporting seed of each model, including the screening seed.

    The screening fits record the full-grid protocol, so the winners are fitted again
    under the locked protocol instead of being reused.
    """
    return locked_model_runs(protocol)



def freeze_searched(
    protocol: PrimaryProtocol, output_root: Path, *, device: str = "auto"
) -> Path:
    """Freeze the refitted models after replaying each checkpoint on validation."""
    jobs = refit_runs(protocol)
    return freeze_validation_runs(
        protocol,
        output_root,
        validation_paths={(job.model, job.gap, job.seed): job.relative_path for job in jobs},
        model_configs={name: configs[0] for name, configs in protocol.model_candidates.items()},
        device=device,
    )


def _test_ap(test_dir: Path, models: list[str]) -> pd.Series:
    """Return mean test AP by model and gap for physical fits of the listed models."""
    scores = pd.read_csv(test_dir / "test_metrics.csv", float_precision="round_trip")
    scores = scores.drop_duplicates([*FIT_KEYS, "fitted_seed"])
    scores = scores.loc[scores["model"].isin(models)]
    return scores.groupby(FIT_KEYS, sort=False)["average_precision"].mean()


def compare_hyperparameter_search(
    search: PrimaryProtocol,
    selection: dict[str, Any],
    locked_selection: dict[str, Any],
    search_output: Path,
    locked_output: Path,
    validation_scores: ScreeningScores,
) -> pd.DataFrame:
    """Compare the searched and locked configurations on validation and test data."""
    changed = _changed_models(search, selection, locked_selection)
    locked_ap = _test_ap(locked_output / "test", list(search.model_candidates))
    searched_ap = _test_ap(search_output / "test", changed) if changed else None

    rows = []
    for model in search.model_candidates:
        locked_index = locked_candidate(
            search, model, locked_selection["models"][model]["model_config"]
        )
        searched_index = selection["models"][model]["candidate"]
        validation = validation_scores[model]
        for gap in search.gaps:
            locked = locked_ap.loc[(model, gap)]
            if model in changed:
                if searched_ap is None or (model, gap) not in searched_ap.index:
                    raise ValueError(f"Missing searched test AP for {model} at gap {gap}.")
                searched = searched_ap.loc[(model, gap)]
            else:
                searched = locked
            rows.append(
                {
                    "model": model,
                    "warning_gap_days": gap,
                    "locked_candidate": locked_index,
                    "searched_candidate": searched_index,
                    "configuration_changed": model in changed,
                    "locked_mean_validation_ap": pd.Series(validation[locked_index]).mean(),
                    "searched_mean_validation_ap": pd.Series(validation[searched_index]).mean(),
                    "locked_mean_test_ap": locked,
                    "searched_mean_test_ap": searched,
                    "test_ap_change": searched - locked,
                }
            )
    table = pd.DataFrame(rows)
    for label in ("locked", "searched"):
        rank = table.groupby("warning_gap_days")[f"{label}_mean_test_ap"]
        table[f"{label}_ap_rank"] = rank.rank(method="min", ascending=False).astype(int)
    return table


def write_search_table(
    search: PrimaryProtocol,
    selection: dict[str, Any],
    locked_selection: dict[str, Any],
    search_output: Path,
    locked_output: Path,
    validation_scores: ScreeningScores,
    destination: Path = DEFAULT_SEARCH_TABLE,
) -> pd.DataFrame:
    """Audit both test inputs on the same cohort and publish the comparison."""
    if search_output.resolve() == locked_output.resolve():
        raise ValueError("Use separate directories for the locked and searched test runs.")
    locked_protocol = searched_protocol(search, locked_selection, list(search.model_candidates))
    audit_primary_test(locked_protocol, locked_output, locked_output / FROZEN_VALIDATION_FILENAME)
    changed = _changed_models(search, selection, locked_selection)
    if changed:
        audit_primary_test(
            searched_protocol(search, selection, changed),
            search_output,
            search_output / FROZEN_VALIDATION_FILENAME,
        )
    table = compare_hyperparameter_search(
        search, selection, locked_selection, search_output, locked_output, validation_scores
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".search-report-", dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        table.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(destination)
    return table


def run_search(
    action: str,
    primary: PrimaryProtocol,
    locked_selection: dict[str, Any],
    *,
    output_root: Path = DEFAULT_SEARCH_OUTPUT,
    locked_output: Path | None = None,
    screening_summary: Path | None = None,
    table: Path = DEFAULT_SEARCH_TABLE,
    device: str = "auto",
) -> Any:
    """Run one stage of the expanded-cohort hyperparameter search."""
    search = expanded_search_protocol(primary)
    selection_file = output_root / SELECTION_FILENAME
    if action == "plan":
        return search.screening_runs()
    if action == "screen":
        return run_primary_screening(search, search.screening_runs(), output_root, device=device)
    summary = screening_summary or output_root / SCREENING_SUMMARY_FILENAME
    if action in ("lock", "export-screening"):
        scores = collect_screening_scores(
            search, output_root, require_fit_artifacts=action == "lock"
        )
        selection = select_configurations_from_scores(search, scores)
        if action == "lock":
            write_primary_selection(selection, selection_file)
        elif selection_file.exists():
            recorded = yaml.safe_load(selection_file.read_text(encoding="utf-8"))
            if selection != recorded:
                raise ValueError("Original screening scores do not match the saved selection.")
        _write_screening_summary(search, scores, summary)
        return selection if action == "lock" else summary

    if screening_summary is not None and not summary.is_file():
        raise ValueError(f"Original screening scores are missing at {summary}.")
    scores = _read_screening_scores(search, output_root, summary)
    selection = select_configurations_from_scores(search, scores)
    if selection != yaml.safe_load(selection_file.read_text(encoding="utf-8")):
        raise ValueError("The saved selection does not match the expanded screening scores.")
    models = _changed_models(search, selection, locked_selection)
    if action == "report":
        if locked_output is None:
            raise ValueError("Specify the locked test run directory with --locked-output.")
        return write_search_table(
            search, selection, locked_selection, output_root, locked_output, scores, table
        )
    if action == "changed":
        return models
    fitted = searched_protocol(search, selection, models)
    if action == "fit":
        if not models:
            return 0
        return run_final_validation(fitted, refit_runs(fitted), output_root, device=device)
    if action in ("freeze", "test") and not models:
        return "All searched winners use the locked configurations. Reuse the locked test results."
    lock = output_root / FROZEN_VALIDATION_FILENAME
    if action == "freeze":
        return freeze_searched(fitted, output_root, device=device)
    if action == "test":
        return evaluate_frozen_primary(fitted, output_root, lock, device=device)
    raise ValueError(f"Unknown action: {action}")
