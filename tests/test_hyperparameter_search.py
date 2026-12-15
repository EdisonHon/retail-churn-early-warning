"""Check the expanded-cohort hyperparameter search and its comparison table."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from retail_churn.training import hyperparameter_search as search_module
from retail_churn.training.hyperparameter_search import (
    compare_hyperparameter_search,
    expanded_search_protocol,
    locked_candidate,
    refit_runs,
    searched_protocol,
)
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_selection import DEFAULT_SELECTION


def _selection(protocol, candidates: dict[str, int]) -> dict:
    return {
        "models": {
            model: {
                "candidate": index,
                "model_config": protocol.model_candidates[model][index - 1],
            }
            for model, index in candidates.items()
        }
    }


def test_search_protocol_keeps_the_grid_and_refits_every_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = load_primary_protocol()
    receipt = {
        "data_config_sha256": "expanded-data",
        "split_counts_per_gap": {
            split: dict(expected, rows=expected["rows"] + 1)
            for split, expected in primary.splits.items()
        },
    }
    monkeypatch.setattr(
        search_module, "read_expanded_dataset", lambda *_args: ({}, receipt)
    )
    search = expanded_search_protocol(primary)
    assert search.model_candidates == primary.model_candidates
    assert len(search.screening_runs()) == 96
    assert search.fingerprint != primary.fingerprint

    selection = _selection(search, {"lstm": 1, "gru": 1})
    fitted = searched_protocol(search, selection, ["lstm", "gru"])
    assert set(fitted.model_candidates) == {"lstm", "gru"}
    runs = refit_runs(fitted)
    # Two sequence models, four gaps, and all three seeds, including the screening seed.
    assert len(runs) == len({run.relative_path for run in runs}) == 24
    assert {run.seed for run in runs} == {4776, 4777, 4778}


def test_locked_candidate_matches_the_published_selection() -> None:
    primary = load_primary_protocol()
    locked = yaml.safe_load(DEFAULT_SELECTION.read_text(encoding="utf-8"))
    for model, winner in locked["models"].items():
        assert locked_candidate(primary, model, winner["model_config"]) == winner["candidate"]


def test_comparison_reports_changed_models_from_the_searched_test_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = load_primary_protocol()
    search = primary.model_candidates and type(primary)(
        data_config=Path("unused"),
        data_config_hash="test",
        gaps=(0, 30),
        screening_seed=primary.screening_seed,
        seeds=primary.seeds,
        splits=primary.splits,
        model_candidates=primary.model_candidates,
        sequence_training=primary.sequence_training,
    )
    candidates = {model: 1 for model in search.model_candidates}
    selection = _selection(search, candidates)
    locked = _selection(search, candidates | {"lstm": 2})
    # The searched LSTM (candidate 1) differs from the locked LSTM (candidate 2).
    assert selection["models"]["lstm"]["model_config"] != locked["models"]["lstm"]["model_config"]

    locked_dir, search_dir = tmp_path / "locked", tmp_path / "search"

    validation = {}
    for job in search.screening_runs():
        validation[tmp_path / "search" / job.relative_path] = {
            "average_precision": 0.4 + 0.01 * job.candidate
        }
    monkeypatch.setattr(
        search_module, "read_primary_validation", lambda path, *_a, **_k: ({}, validation[path])
    )

    def metrics(ap: float) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "model": model,
                    "warning_gap_days": gap,
                    "fitted_seed": 4776,
                    "average_precision": ap,
                }
                for model in search.model_candidates
                for gap in (0, 30)
            ]
        )

    for directory, ap in ((locked_dir, 0.50), (search_dir, 0.55)):
        (directory / "test").mkdir(parents=True)
        metrics(ap).to_csv(directory / "test/test_metrics.csv", index=False)

    table = compare_hyperparameter_search(search, selection, locked, search_dir, locked_dir)
    assert set(table["model"]) == set(search.model_candidates)
    lstm = table.loc[table["model"].eq("lstm")].set_index("warning_gap_days")
    gru = table.loc[table["model"].eq("gru")].set_index("warning_gap_days")
    assert lstm["configuration_changed"].all() and not gru["configuration_changed"].any()
    assert lstm["test_ap_change"].tolist() == pytest.approx([0.05, 0.05])
    assert gru["test_ap_change"].tolist() == [0.0, 0.0]
    assert lstm["locked_mean_validation_ap"].tolist() == pytest.approx([0.42, 0.42])
    assert lstm["searched_mean_validation_ap"].tolist() == pytest.approx([0.41, 0.41])
    assert lstm.loc[30, "searched_ap_rank"] == 1 and gru.loc[30, "searched_ap_rank"] == 2
