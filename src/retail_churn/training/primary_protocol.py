"""Define the approved offline experiment and expand the validation screening grid."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from retail_churn.data.model_inputs import ACTIVE_SPLITS, ModelInputs
from retail_churn.training.tabular_baseline import BASELINE_MODELS
from retail_churn.utils.paths import PROJECT_ROOT, project_path

DEFAULT_PROTOCOL = PROJECT_ROOT / "configs/primary_experiment.yaml"
DEFAULT_PRIMARY_OUTPUT = PROJECT_ROOT / "outputs/experiments/primary_60_day"
PRIMARY_MODELS = (*BASELINE_MODELS, "lstm", "gru", "cnn_lstm", "attention_lstm")


@dataclass(frozen=True)
class ScreeningRun:
    """Identify one candidate fit on one warning gap at the screening seed."""

    model: str
    candidate: int
    gap: int
    seed: int
    model_config: dict[str, Any]

    @property
    def output_root(self) -> Path:
        """Return the candidate namespace used by the existing validation trainers."""
        return Path("screening") / f"candidate_{self.candidate:02d}"

    @property
    def relative_path(self) -> Path:
        """Return the run directory relative to the primary experiment output root."""
        return self.output_root / self.model / f"gap_{self.gap}d" / f"seed_{self.seed}"


@dataclass(frozen=True)
class PrimaryProtocol:
    """Keep all approved choices together so resumed runs use the same protocol."""

    data_config: Path
    data_config_hash: str
    gaps: tuple[int, ...]
    screening_seed: int
    seeds: tuple[int, ...]
    splits: dict[str, dict[str, int]]
    model_candidates: dict[str, list[dict[str, Any]]]
    sequence_training: dict[str, Any]
    weekly_variant: str = "standard"
    input_gaps: tuple[int, ...] | None = None

    @property
    def fingerprint(self) -> str:
        """Hash the fixed settings and ordered candidate lists used to generate a run."""
        data = {
            "data_config_hash": self.data_config_hash,
            "gaps": self.gaps,
            "screening_seed": self.screening_seed,
            "seeds": self.seeds,
            "splits": self.splits,
            "model_candidates": self.model_candidates,
            "sequence_training": self.sequence_training,
        }
        # Keep the standard fingerprint compatible with the frozen primary artifacts.
        if self.weekly_variant != "standard":
            data["weekly_variant"] = self.weekly_variant
        if self.input_gaps is not None:
            data["input_gaps"] = self.input_gaps
        return _config_fingerprint(data)

    def screening_runs(self) -> list[ScreeningRun]:
        """List every candidate and gap in the approved expansion order."""
        return [
            ScreeningRun(name, index, gap, self.screening_seed, config)
            for name, candidates in self.model_candidates.items()
            for index, config in enumerate(candidates, start=1)
            for gap in self.gaps
        ]

    def check_split_sizes(self, inputs: ModelInputs) -> None:
        """Check expected week counts and row counts on the existing offline dataset."""
        weeks = inputs.target_week_counts()
        rows = inputs.split_counts()
        expected_gaps = self.gaps if self.input_gaps is None else self.input_gaps
        if (
            tuple(rows.index) != expected_gaps
            or not set(self.gaps).issubset(expected_gaps)
            or any(
                weeks[split] != self.splits[split]["weeks"]
                or not rows[split].eq(self.splits[split]["rows"]).all()
                for split in ACTIVE_SPLITS
            )
        ):
            raise ValueError("Prepared inputs do not match the approved offline split and gaps.")


def load_primary_protocol(path: Path = DEFAULT_PROTOCOL) -> PrimaryProtocol:
    """Resolve the primary grid against the checked-in per-model settings."""
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    data_config = project_path(settings["data_config"])
    sequence_training = yaml.safe_load(
        (PROJECT_ROOT / "configs/experiment.yaml").read_text(encoding="utf-8")
    )["sequence_training"]

    grids = settings["candidates"]
    if tuple(grids) != PRIMARY_MODELS:
        raise ValueError("The primary protocol must specify the six models in the approved order.")
    model_candidates = {}
    for name, grid in grids.items():
        defaults = yaml.safe_load(
            (PROJECT_ROOT / "configs/models" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        models = [
            defaults | dict(zip(grid, values, strict=True)) for values in product(*grid.values())
        ]
        if len(models) != 4 or len({json.dumps(model, sort_keys=True) for model in models}) != 4:
            raise ValueError(f"Expected four distinct candidates for {name}.")
        model_candidates[name] = models

    return PrimaryProtocol(
        data_config=data_config,
        data_config_hash=_config_fingerprint(
            yaml.safe_load(data_config.read_text(encoding="utf-8"))
        ),
        gaps=tuple(settings["warning_gap_days"]),
        screening_seed=settings["screening_seed"],
        seeds=tuple(settings["seeds"]),
        splits=settings["splits"],
        model_candidates=model_candidates,
        sequence_training=sequence_training,
    )


def _config_fingerprint(config: dict[str, Any]) -> str:
    """Hash configuration values without depending on editor line endings."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
