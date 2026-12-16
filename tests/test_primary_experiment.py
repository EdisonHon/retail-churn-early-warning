"""Verify the primary model budget and validation-only screening on synthetic samples."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from retail_churn.data.model_inputs import ModelInputBatch
from retail_churn.training import primary_screening
from retail_churn.training.primary_protocol import load_primary_protocol
from retail_churn.training.primary_screening import run_primary_screening, screening_status


def test_primary_protocol_expands_the_approved_screening_matrix() -> None:
    protocol = load_primary_protocol()
    jobs = protocol.screening_runs()
    assert len(jobs) == 96
    assert len({job.relative_path for job in jobs}) == len(jobs)
    assert protocol.gaps == (0, 7, 14, 30)
    assert protocol.seeds == (4776, 4777, 4778)
    assert {job.seed for job in jobs} == {4776}
    assert [config["C"] for config in protocol.model_candidates["logistic_regression"]] == [
        0.01,
        0.1,
        1,
        10,
    ]
    assert [
        (config["max_depth"], config["min_child_weight"])
        for config in protocol.model_candidates["xgboost"]
    ] == [(3, 5), (3, 1), (6, 5), (6, 1)]


@pytest.fixture
def synthetic_screening(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Fit one real Logistic candidate using tiny train and validation batches."""
    original = load_primary_protocol()
    candidates = {"logistic_regression": original.model_candidates["logistic_regression"]}
    protocol = replace(
        original,
        gaps=(0,),
        splits={split: {"weeks": 1, "rows": 8} for split in original.splits},
        model_candidates=candidates,
    )
    requested_splits = []

    class SyntheticInputs:
        """Provide deterministic inputs and record which partitions were requested."""

        def __init__(self, _path: Path, *, weekly_variant: str = "standard") -> None:
            self.weekly_variant = weekly_variant

        def split_counts(self) -> pd.DataFrame:
            """Return the synthetic row counts in the usual format."""
            return pd.DataFrame({split: [8] for split in protocol.splits}, index=[0])

        def target_week_counts(self) -> pd.Series:
            """Return the synthetic target week counts by split."""
            return pd.Series({split: 1 for split in protocol.splits})

        def select(self, split: str, gap: int) -> ModelInputBatch:
            """Construct the requested sample rows in matching feature order."""
            requested_splits.append(split)
            offset = {"train": 0, "validation": 8, "test": 16}[split]
            ids = np.arange(8) + offset
            labels = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
            metadata = pd.DataFrame(
                {
                    "SampleID": ids,
                    "CustomerID": ids + 100,
                    "TargetStart": pd.Timestamp("2020-01-06") + pd.Timedelta(offset, unit="D"),
                    "WarningGapDays": gap,
                    "Split": split,
                    "Label": labels,
                }
            )
            tabular = pd.DataFrame({"recency_days": np.arange(8)}, index=ids)
            weekly = np.full((8, 13, 8), self.weekly_variant == "no_clipping", dtype=np.float32)
            return ModelInputBatch(metadata, tabular, weekly, labels)

    monkeypatch.setattr(primary_screening, "ModelInputs", SyntheticInputs)
    checkpoint_root = tmp_path / "primary"
    job = protocol.screening_runs()[0]
    return protocol, checkpoint_root, job, requested_splits, SyntheticInputs


def test_primary_screening_resumes_and_refuses_conflicting_artifacts(synthetic_screening) -> None:
    protocol, root, job, requested_splits, _ = synthetic_screening
    assert screening_status(protocol, [job], root)["pending"] == [job.relative_path]
    assert run_primary_screening(protocol, [job], root, device="cpu") == 1
    assert requested_splits == ["train", "validation"]
    assert screening_status(protocol, [job], root)["complete"] == [job.relative_path]
    assert run_primary_screening(protocol, [job], root, device="cpu") == 0
    assert requested_splits == ["train", "validation"]

    directory = root / job.relative_path
    run_config = json.loads((directory / "run_config.json").read_text())
    assert run_config["model_config"]["C"] == 0.01
    assert run_config["model_config"]["class_weight"] == "balanced"
    assert (directory / "best_model.joblib").is_file()
    assert (
        pd.read_parquet(directory / "validation_predictions.parquet")["Split"]
        .eq("validation")
        .all()
    )

    run_config["seed"] = 999
    (directory / "run_config.json").write_text(json.dumps(run_config), encoding="utf-8")
    assert screening_status(protocol, [job], root)["conflict"] == [job.relative_path]
    with pytest.raises(ValueError, match="Conflicting screening artifacts"):
        run_primary_screening(protocol, [job], root, device="cpu")
    assert requested_splits == ["train", "validation"]


def test_frozen_test_requires_complete_matching_choices_before_opening_test_rows(
    synthetic_screening, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retail_churn.evaluation import primary_test

    protocol, root, job, requested_splits, synthetic_inputs = synthetic_screening
    monkeypatch.setattr(primary_test, "ModelInputs", synthetic_inputs)
    run_primary_screening(protocol, [job], root, device="cpu")

    saved = root / job.relative_path
    metrics = json.loads((saved / "validation_metrics.json").read_text(encoding="utf-8"))
    entry = {
        "model": job.model,
        "warning_gap_days": job.gap,
        "validation_run": job.relative_path.as_posix(),
        "threshold": metrics["threshold"],
        "checkpoint_sha256": primary_test.checkpoint_sha256(saved / "best_model.joblib"),
    }
    entries = [entry | {"seed": seed} for seed in protocol.seeds]
    lock_file = root / "frozen_validation_runs.json"

    def freeze(runs: list[dict]) -> None:
        """Write a candidate lock manifest for the synthetic test suite."""
        lock_file.write_text(
            json.dumps({"primary_protocol": protocol.fingerprint, "runs": runs}), encoding="utf-8"
        )

    freeze(entries[:-1])
    with pytest.raises(ValueError, match="every model, gap, and seed slot"):
        primary_test.evaluate_frozen_primary(protocol, root, lock_file)
    freeze([entries[0] | {"checkpoint_sha256": "changed"}, *entries[1:]])
    with pytest.raises(ValueError, match="checksum"):
        primary_test.evaluate_frozen_primary(protocol, root, lock_file)
    freeze([entries[0] | {"threshold": 1 - entry["threshold"]}, *entries[1:]])
    with pytest.raises(ValueError, match="cutoff"):
        primary_test.evaluate_frozen_primary(protocol, root, lock_file)
    assert requested_splits == ["train", "validation"]
    assert not (root / "test").exists()

    freeze(entries)
    output = primary_test.evaluate_frozen_primary(protocol, root, lock_file, device="cpu")
    assert requested_splits == ["train", "validation", "test"]
    scores = pd.read_csv(output / "test_metrics.csv", float_precision="round_trip")
    assert scores["seed"].tolist() == list(protocol.seeds)
    assert scores["fitted_seed"].eq(protocol.screening_seed).all()
    assert scores["threshold"].eq(metrics["threshold"]).all()
    assert scores["prediction_file"].nunique() == 1
    predictions = pd.read_parquet(output / scores["prediction_file"].iloc[0])
    assert predictions["SampleID"].tolist() == list(range(16, 24))
    assert predictions["Split"].eq("test").all()
    assert scores["average_precision"].eq(1.0).all()


@pytest.mark.parametrize(("module", "model"), [("xgboost", "xgboost"), ("torch", "gru")])
def test_primary_checkpoint_supports_frozen_test_replay(
    synthetic_screening, monkeypatch: pytest.MonkeyPatch, module: str, model: str
) -> None:
    pytest.importorskip(module)
    from retail_churn.evaluation import primary_test

    base, root, _, requested_splits, synthetic_inputs = synthetic_screening
    monkeypatch.setattr(primary_test, "ModelInputs", synthetic_inputs)
    original = load_primary_protocol()
    protocol = replace(
        base,
        seeds=(base.screening_seed,),
        model_candidates={model: original.model_candidates[model]},
        sequence_training=original.sequence_training | {"max_epochs": 2},
    )
    job = protocol.screening_runs()[0]
    assert run_primary_screening(protocol, [job], root, device="cpu") == 1
    assert requested_splits == ["train", "validation"]
    assert screening_status(protocol, [job], root)["complete"] == [job.relative_path]

    directory = root / job.relative_path
    metrics = json.loads((directory / "validation_metrics.json").read_text(encoding="utf-8"))
    checkpoint = directory / primary_screening.checkpoint_name(model)
    lock = root / "frozen_validation_runs.json"
    lock.write_text(
        json.dumps(
            {
                "primary_protocol": protocol.fingerprint,
                "runs": [
                    {
                        "model": model,
                        "warning_gap_days": job.gap,
                        "seed": job.seed,
                        "validation_run": job.relative_path.as_posix(),
                        "threshold": metrics["threshold"],
                        "checkpoint_sha256": primary_test.checkpoint_sha256(checkpoint),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    output = primary_test.evaluate_frozen_primary(protocol, root, lock, device="cpu")
    assert requested_splits == ["train", "validation", "test"]
    score = pd.read_csv(output / "test_metrics.csv", float_precision="round_trip").iloc[0]
    assert score["threshold"] == metrics["threshold"]
    test_predictions = pd.read_parquet(output / score["prediction_file"])
    assert test_predictions["SampleID"].tolist() == list(range(16, 24))
    assert test_predictions["Probability"].between(0, 1).all()


def test_final_validation_plan_preserves_all_locked_settings() -> None:
    from retail_churn.training.primary_final_validation import final_validation_runs
    from retail_churn.training.primary_selection import DEFAULT_SELECTION

    protocol = load_primary_protocol()
    selection = yaml.safe_load(DEFAULT_SELECTION.read_text(encoding="utf-8"))
    jobs = final_validation_runs(protocol, selection)
    assert len(jobs) == len({job.relative_path for job in jobs}) == 40
    assert {job.model for job in jobs} == set(protocol.model_candidates) - {"logistic_regression"}
    assert {job.gap for job in jobs} == set(protocol.gaps)
    assert {job.seed for job in jobs} == {4777, 4778}
    assert all(job.model_config == selection["models"][job.model]["model_config"] for job in jobs)


def test_freeze_replays_validation_and_preserves_the_published_lock(
    synthetic_screening,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from retail_churn.training import primary_validation_lock

    protocol, root, job, requested_splits, synthetic_inputs = synthetic_screening
    monkeypatch.setattr(primary_validation_lock, "ModelInputs", synthetic_inputs)
    run_primary_screening(protocol, [job], root, device="cpu")
    selection = {
        "models": {job.model: {"candidate": job.candidate, "model_config": job.model_config}}
    }

    path = primary_validation_lock.freeze_primary_validation(
        protocol, selection, root, device="cpu"
    )
    assert requested_splits == ["train", "validation", "validation"]
    locked = json.loads(path.read_text(encoding="utf-8"))
    assert (
        primary_validation_lock.freeze_primary_validation(protocol, selection, root, device="cpu")
        == path
    )
    assert json.loads(path.read_text(encoding="utf-8")) == locked
    assert locked["primary_protocol"] == protocol.fingerprint
    assert [entry["seed"] for entry in locked["runs"]] == list(protocol.seeds)
    assert {entry["validation_run"] for entry in locked["runs"]} == {job.relative_path.as_posix()}
    config_path = root / job.relative_path / "validation_metrics.json"
    metrics = json.loads(config_path.read_text(encoding="utf-8"))
    assert {entry["threshold"] for entry in locked["runs"]} == {metrics["threshold"]}

    metrics["threshold"] = 0 if metrics["threshold"] else 1
    config_path.write_text(json.dumps(metrics), encoding="utf-8")
    with pytest.raises(ValueError, match="validation metrics or cutoff"):
        primary_validation_lock.freeze_primary_validation(protocol, selection, root, device="cpu")
    assert json.loads(path.read_text(encoding="utf-8")) == locked


def test_freeze_waits_for_all_additional_validation_fits(synthetic_screening) -> None:
    from retail_churn.training.primary_validation_lock import freeze_primary_validation

    base, root, _, requested_splits, _ = synthetic_screening
    configs = load_primary_protocol().model_candidates["xgboost"]
    protocol = replace(base, model_candidates={"xgboost": configs})
    selection = {"models": {"xgboost": {"candidate": 1, "model_config": configs[0]}}}

    with pytest.raises(ValueError, match="2 pending"):
        freeze_primary_validation(protocol, selection, root, device="cpu")
    assert requested_splits == []
    assert not root.exists()


def test_primary_test_audit_rejects_changed_cutoffs_metrics_and_sample_order(
    synthetic_screening, monkeypatch: pytest.MonkeyPatch
) -> None:
    from retail_churn.evaluation import primary_test, primary_test_audit
    from retail_churn.evaluation.significance import write_significance_table
    from retail_churn.training import primary_validation_lock

    protocol, root, job, _, synthetic_inputs = synthetic_screening
    for module in (primary_test, primary_test_audit, primary_validation_lock):
        monkeypatch.setattr(module, "ModelInputs", synthetic_inputs)

    run_primary_screening(protocol, [job], root, device="cpu")
    selection = {
        "models": {job.model: {"candidate": job.candidate, "model_config": job.model_config}}
    }
    lock = primary_validation_lock.freeze_primary_validation(
        protocol, selection, root, device="cpu"
    )
    output = primary_test.evaluate_frozen_primary(protocol, root, lock, device="cpu")
    report = primary_test_audit.audit_primary_test(protocol, root, lock)
    assert report.slots == 3 and report.prediction_files == 1
    assert report.stored_prediction_rows == 8 and report.logical_prediction_rows == 24

    scores_path = output / "test_metrics.csv"
    unchanged = scores_path.read_bytes()
    scores = pd.read_csv(scores_path, float_precision="round_trip")
    altered = scores.copy()
    altered.loc[1, "threshold"] = 0.0 if scores.loc[1, "threshold"] != 0.0 else 1.0
    altered.to_csv(scores_path, index=False)
    with pytest.raises(ValueError, match="validation cutoff"):
        primary_test_audit.audit_primary_test(protocol, root, lock)

    altered = scores.copy()
    altered.loc[0, "average_precision"] = 0.0
    altered.to_csv(scores_path, index=False)
    with pytest.raises(ValueError, match="metric average_precision"):
        primary_test_audit.audit_primary_test(protocol, root, lock)

    scores_path.write_bytes(unchanged)
    predictions_path = output / scores.loc[0, "prediction_file"]
    pd.read_parquet(predictions_path).iloc[::-1].to_parquet(predictions_path, index=False)
    table = root / "significance.csv"
    table.write_text("existing result", encoding="utf-8")
    with pytest.raises(AssertionError, match="test samples"):
        write_significance_table(output, table, protocol=protocol, lock_file=lock)
    predictions_path.rename(predictions_path.with_name("removed_predictions.parquet"))
    with pytest.raises(ValueError, match="prediction files do not match"):
        write_significance_table(output, table, protocol=protocol, lock_file=lock)
    assert table.read_text(encoding="utf-8") == "existing result"


def test_no_clipping_uses_its_own_inputs_at_fit_freeze_and_test(
    synthetic_screening, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    from retail_churn.evaluation import primary_test, primary_test_audit
    from retail_churn.training import no_clipping, primary_final_validation, primary_validation_lock

    base, root, _, _, synthetic_inputs = synthetic_screening
    primary = replace(
        base,
        seeds=(base.screening_seed,),
        model_candidates={"gru": load_primary_protocol().model_candidates["gru"]},
        sequence_training=base.sequence_training | {"max_epochs": 2},
    )
    winner = primary.model_candidates["gru"][0]
    selection = {
        "primary_protocol": primary.fingerprint,
        "models": {"gru": {"model_config": winner}},
    }
    variant = no_clipping.no_clipping_protocol(primary, selection)
    jobs = no_clipping.no_clipping_runs(variant)
    assert len(jobs) == 1 and jobs[0].seed == primary.screening_seed
    assert variant.fingerprint != primary.fingerprint

    class TrackedInputs(synthetic_inputs):
        """Record the weekly array used by every split request."""

        def select(self, split: str, gap: int) -> ModelInputBatch:
            calls.append((self.weekly_variant, split))
            return super().select(split, gap)

    calls = []
    for module in (
        no_clipping,
        primary_final_validation,
        primary_validation_lock,
        primary_test,
        primary_test_audit,
    ):
        monkeypatch.setattr(module, "ModelInputs", TrackedInputs)
    no_clipping.check_no_clipping_inputs(variant)
    calls.clear()

    with pytest.raises(ValueError, match="1 pending"):
        no_clipping.freeze_no_clipping_validation(variant, root, device="cpu")
    assert calls == []
    assert primary_final_validation.run_final_validation(variant, jobs, root, device="cpu") == 1
    assert calls == [("no_clipping", "train"), ("no_clipping", "validation")]
    config = json.loads(
        (root / jobs[0].relative_path / "run_config.json").read_text(encoding="utf-8")
    )
    assert config["weekly_variant"] == "no_clipping" and config["model_config"] == winner

    lock_file = no_clipping.freeze_no_clipping_validation(variant, root, device="cpu")
    frozen = json.loads(lock_file.read_text(encoding="utf-8"))
    assert frozen["weekly_variant"] == "no_clipping" and len(frozen["runs"]) == 1
    assert calls[-1] == ("no_clipping", "validation")
    output = primary_test.evaluate_frozen_primary(variant, root, lock_file, device="cpu")
    assert calls[-1] == ("no_clipping", "test")
    receipt = json.loads((output / "test_run.json").read_text(encoding="utf-8"))
    assert receipt["weekly_variant"] == "no_clipping"
    assert primary_test_audit.audit_primary_test(variant, root, lock_file).slots == 1
