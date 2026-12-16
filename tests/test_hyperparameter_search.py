"""Check the expanded-cohort hyperparameter search and its comparison table."""

import json
from dataclasses import replace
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
    run_search,
    searched_protocol,
)
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_selection import DEFAULT_SELECTION, write_primary_selection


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
    tmp_path: Path,
) -> None:
    primary = load_primary_protocol()
    search = replace(primary, gaps=(0, 30))
    candidates = {model: 1 for model in search.model_candidates}
    selection = _selection(search, candidates)
    locked = _selection(search, candidates | {"lstm": 2})
    # The searched LSTM (candidate 1) differs from the locked LSTM (candidate 2).
    assert selection["models"]["lstm"]["model_config"] != locked["models"]["lstm"]["model_config"]

    locked_dir, search_dir = tmp_path / "locked", tmp_path / "search"

    validation = {
        model: {index: dict.fromkeys(search.gaps, 0.4 + 0.01 * index) for index in (1, 2)}
        for model in search.model_candidates
    }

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

    table = compare_hyperparameter_search(search, selection, locked, search_dir, locked_dir, validation)
    assert set(table["model"]) == set(search.model_candidates)
    lstm = table.loc[table["model"].eq("lstm")].set_index("warning_gap_days")
    gru = table.loc[table["model"].eq("gru")].set_index("warning_gap_days")
    assert lstm["configuration_changed"].all() and not gru["configuration_changed"].any()
    assert lstm["test_ap_change"].tolist() == pytest.approx([0.05, 0.05])
    assert gru["test_ap_change"].tolist() == [0.0, 0.0]
    assert lstm["locked_mean_validation_ap"].tolist() == pytest.approx([0.42, 0.42])
    assert lstm["searched_mean_validation_ap"].tolist() == pytest.approx([0.41, 0.41])
    assert lstm.loc[30, "searched_ap_rank"] == 1 and gru.loc[30, "searched_ap_rank"] == 2

    path = search_dir / "test/test_metrics.csv"
    incomplete = metrics(0.55).loc[lambda rows: rows["model"].ne("lstm")]
    incomplete.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing searched test AP for lstm"):
        compare_hyperparameter_search(search, selection, locked, search_dir, locked_dir, validation)


def test_report_uses_exported_scores_and_reuses_all_identical_winners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    primary = load_primary_protocol()
    locked = yaml.safe_load(DEFAULT_SELECTION.read_text(encoding="utf-8"))
    search = replace(primary, data_config_hash="expanded-data")
    monkeypatch.setattr(search_module, "expanded_search_protocol", lambda _: search)

    # 1. Write original validation metadata for all 96 synthetic screening fits.
    raw = tmp_path / "original"
    for job in search.screening_runs():
        directory = raw / job.relative_path
        directory.mkdir(parents=True)
        config = {
            "model": job.model,
            "warning_gap_days": job.gap,
            "seed": job.seed,
            "primary_protocol": search.fingerprint,
            "training_rows": search.splits["train"]["rows"],
            "validation_rows": search.splits["validation"]["rows"],
            "model_config": job.model_config,
            "trainer_settings": search.sequence_training | {
                key: job.model_config[key] for key in ("batch_size", "learning_rate")
                if key in job.model_config
            },
        }
        winner = locked["models"][job.model]["candidate"]
        (directory / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        (directory / "validation_metrics.json").write_text(
            json.dumps({"average_precision": 0.6 if job.candidate == winner else 0.5, "threshold": 0.4}),
            encoding="utf-8",
        )

    # 2. Recreate a release with the summary and lock, but no individual screening files.
    summary = run_search("export-screening", primary, locked, output_root=raw)
    selection = dict(locked, primary_protocol=search.fingerprint)
    selection["models"] = {
        model: dict(
            entry,
            mean_validation_average_precision=0.6,
            validation_average_precision_by_gap=dict.fromkeys(search.gaps, 0.6),
        )
        for model, entry in locked["models"].items()
    }
    archived = tmp_path / "release"
    archived.mkdir()
    write_primary_selection(selection, archived / search_module.SELECTION_FILENAME)
    locked_output = tmp_path / "locked"
    (locked_output / "test").mkdir(parents=True)
    pd.DataFrame(
        [
            {"model": model, "warning_gap_days": gap, "fitted_seed": 4776, "average_precision": 0.6}
            for model in search.model_candidates
            for gap in search.gaps
        ]
    ).to_csv(locked_output / "test/test_metrics.csv", index=False)
    audited = []

    def audit(protocol, output_root, lock_file):
        audited.append((protocol, output_root, lock_file))

    monkeypatch.setattr(search_module, "audit_primary_test", audit)
    table = tmp_path / "report.csv"
    params = dict(output_root=archived, locked_output=locked_output, screening_summary=summary, table=table)
    results = run_search("report", primary, locked, **params)
    assert audited == [(
        searched_protocol(search, locked, list(search.model_candidates)),
        locked_output,
        locked_output / search_module.FROZEN_VALIDATION_FILENAME,
    )]
    assert len(results) == 24
    assert results["test_ap_change"].eq(0).all()
    assert results["locked_mean_validation_ap"].eq(results["searched_mean_validation_ap"]).all()
    assert table.is_file()

    unchanged = table.read_bytes()
    data = yaml.safe_load(summary.read_text(encoding="utf-8"))
    del data["validation_average_precision"]["lstm"][1][0]
    summary.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid screening scores"):
        run_search("report", primary, locked, **params)
    assert table.read_bytes() == unchanged

    missing = tmp_path / "unavailable.yaml"
    with pytest.raises(ValueError, match="Original screening scores are missing"):
        run_search("report", primary, locked, **(params | {"screening_summary": missing}))
