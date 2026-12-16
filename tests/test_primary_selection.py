"""Verify cross-gap candidate ranking and immutability of the primary configuration lock."""

from pathlib import Path

import pytest
import yaml

from retail_churn.training import primary_selection
from retail_churn.training.primary_protocol import load_primary_protocol


def test_primary_selection_averages_all_gaps_and_uses_the_approved_tie_break(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    protocol = load_primary_protocol()
    jobs = {tmp_path / job.relative_path: job for job in protocol.screening_runs()}

    def read_scores(directory: Path, *_args, **_kwargs) -> tuple[dict, dict]:
        """Give one candidate a strong single gap and two others the same best mean."""
        job = jobs[directory]
        scores = {
            1: (0.9, 0.1, 0.1, 0.1),
            2: (0.4, 0.4, 0.4, 0.4),
            3: (0.5, 0.3, 0.5, 0.3),
            4: (0.1, 0.1, 0.1, 0.1),
        }
        config = {"model_config": job.model_config}
        return config, {"average_precision": scores[job.candidate][protocol.gaps.index(job.gap)]}

    monkeypatch.setattr(
        primary_selection, "screening_status", lambda *_args: {"pending": [], "conflict": []}
    )
    monkeypatch.setattr(primary_selection, "read_primary_validation", read_scores)
    selection = primary_selection.select_primary_configurations(protocol, tmp_path)

    assert len(selection["models"]) == 6
    for name, winner in selection["models"].items():
        assert winner["candidate"] == 2
        assert winner["mean_validation_average_precision"] == 0.4
        assert winner["validation_average_precision_by_gap"] == dict.fromkeys(protocol.gaps, 0.4)
        assert winner["model_config"] == protocol.model_candidates[name][1]

    path = tmp_path / "selected.yaml"
    primary_selection.write_primary_selection(selection, path)
    primary_selection.write_primary_selection(selection, path)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == selection
    with pytest.raises(FileExistsError, match="different primary configuration lock"):
        primary_selection.write_primary_selection(selection | {"screening_seed": 999}, path)
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == selection


def test_primary_selection_rejects_an_incomplete_grid(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="96 pending"):
        primary_selection.select_primary_configurations(load_primary_protocol(), tmp_path)
