"""Describe frozen Attention-LSTM weights and probe the model's attention readout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from retail_churn.data.model_inputs import ModelInputBatch, ModelInputs
from retail_churn.evaluation.checkpoint_predictions import load_sequence_checkpoint
from retail_churn.evaluation.metrics import PREDICTION_COLUMNS
from retail_churn.evaluation.primary_test import FrozenRun, read_frozen_runs
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import PrimaryProtocol

if TYPE_CHECKING:
    from torch import Tensor

    from retail_churn.models.attention_lstm import AttentionLSTMClassifier

PROFILE_TABLE = "attention_weight_profiles.csv"
ABLATION_TABLE = "attention_readout_ablation.csv"
PROFILE_FIGURE = "attention_weight_profiles.png"


@dataclass(frozen=True)
class AttentionReplay:
    """Hold aligned probabilities, weights, and changes from removing two states."""

    probabilities: np.ndarray
    weights: np.ndarray
    absolute_logit_changes: np.ndarray
    absolute_probability_changes: np.ndarray


def attention_with_state_removals(
    model: AttentionLSTMClassifier, weekly: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the original logit and weights, plus logits without the highest and lowest states."""
    import torch

    states, scores = model.encode_for_attention(weekly)
    logits, weights = model.attention_readout(states, scores)
    # Break ties toward opposite ends so equal scores still remove distinct states.
    highest = scores.argmax(dim=1, keepdim=True)
    lowest = scores.size(1) - 1 - scores.flip(dims=(1,)).argmin(dim=1, keepdim=True)
    # Mask only the readout score, then let the ordinary softmax renormalize the other states.
    alternatives = torch.stack(
        [
            model.attention_readout(states, scores.scatter(1, removed, -torch.inf))[0]
            for removed in (highest, lowest)
        ],
        dim=1,
    )
    return logits, weights, alternatives


def replay_attention(run: FrozenRun, batch: ModelInputBatch, *, device: str) -> AttentionReplay:
    """Evaluate one verified checkpoint in the original order and saved batch size."""
    import torch

    from retail_churn.models.attention_lstm import AttentionLSTMClassifier

    model = load_sequence_checkpoint(
        run.model,
        run.checkpoint,
        run.validation_config,
        input_size=batch.weekly.shape[-1],
        device=device,
    )
    if not isinstance(model, AttentionLSTMClassifier):
        raise TypeError("Attention analysis requires a frozen Attention-LSTM checkpoint.")
    target = next(model.parameters()).device
    batch_size = run.validation_config["trainer_settings"]["batch_size"]
    batches = []
    with torch.inference_mode():
        for start in range(0, len(batch.weekly), batch_size):
            weekly = torch.from_numpy(batch.weekly[start : start + batch_size]).to(target)
            logits, weights, alternatives = attention_with_state_removals(model, weekly)
            probabilities = logits.sigmoid()
            changes = (alternatives - logits[:, None]).abs()
            probability_changes = (alternatives.sigmoid() - probabilities[:, None]).abs()
            batches.append(
                tuple(
                    block.cpu().numpy()
                    for block in (probabilities, weights, changes, probability_changes)
                )
            )
    return AttentionReplay(*(np.concatenate(column) for column in zip(*batches, strict=True)))


def _weight_profile(weights: np.ndarray, batch: ModelInputBatch, gap: int) -> pd.DataFrame:
    """Aggregate one fit's weights by bin, for the whole cohort and by observed outcome."""
    intervals = batch.metadata["ObservationEnd"] - batch.metadata["ObservationStart"]
    observation_days = int(intervals.iloc[0].days) + 1
    bins = weights.shape[1]
    end_offsets = -1 - 7 * np.arange(bins - 1, -1, -1)
    start_offsets = np.r_[-observation_days, end_offsets[:-1] + 1]
    cohorts = {
        "all": np.ones(len(weights), dtype=bool),
        "purchased": batch.labels == 0,
        "inactive": batch.labels == 1,
    }
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "warning_gap_days": gap,
                    "outcome": name,
                    "observation_bin": np.arange(1, bins + 1),
                    "start_day_relative_to_warning": start_offsets,
                    "end_day_relative_to_warning": end_offsets,
                    "samples_per_fit": int(rows.sum()),
                    "mean_attention_weight": weights[rows].mean(axis=0, dtype=np.float64),
                }
            )
            for name, rows in cohorts.items()
        ],
        ignore_index=True,
    )


def _readout_summary(replay: AttentionReplay, gap: int) -> dict[str, float | int]:
    """Summarize paired changes from the two state removals for one fitted seed."""
    high_logit, low_logit = replay.absolute_logit_changes.T.astype(np.float64)
    high_prob, low_prob = replay.absolute_probability_changes.T.astype(np.float64)
    return {
        "warning_gap_days": gap,
        "test_samples_per_fit": len(replay.weights),
        "mean_highest_attention_weight": replay.weights.max(axis=1).mean(dtype=np.float64),
        "mean_lowest_attention_weight": replay.weights.min(axis=1).mean(dtype=np.float64),
        "highest_mean_absolute_logit_change": high_logit.mean(),
        "lowest_mean_absolute_logit_change": low_logit.mean(),
        "paired_mean_logit_change_difference": (high_logit - low_logit).mean(),
        "highest_mean_absolute_probability_change": high_prob.mean(),
        "lowest_mean_absolute_probability_change": low_prob.mean(),
        "higher_change_after_removing_highest_fraction": (high_logit > low_logit).mean(),
    }


def plot_attention_profiles(profile: pd.DataFrame, path: Path) -> None:
    """Plot mean trajectories and sample SD across seeds by gap and outcome."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(10.8, 6.6), facecolor="white")
    FigureCanvasAgg(figure)
    gaps = list(profile["warning_gap_days"].unique())
    axes = figure.subplots((len(gaps) + 1) // 2, 2, sharex=True, sharey=True, squeeze=False).ravel()
    figure.subplots_adjust(left=0.11, right=0.97, top=0.83, bottom=0.20, hspace=0.33, wspace=0.13)
    figure.suptitle(
        "Attention across the 90-day observation window",
        x=0.11,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    figure.text(
        0.11,
        0.89,
        "Held-out customers · shaded bands show one standard deviation across seeds",
        fontsize=10,
    )

    bins = int(profile["observation_bin"].max())
    plotted = profile.loc[profile["outcome"].isin(["purchased", "inactive"])]
    upper = (plotted["mean_attention_weight"] + plotted["attention_weight_seed_sd"].fillna(0)).max()
    for axis, gap in zip(axes, gaps, strict=False):
        at_gap = profile.loc[profile["warning_gap_days"].eq(gap)]
        for outcome, label, color, style in (
            ("purchased", "Purchased in target window", "#21618c", "-"),
            ("inactive", "Inactive in target window", "#a34328", "--"),
        ):
            points = at_gap.loc[at_gap["outcome"].eq(outcome)]
            x = points["observation_bin"].to_numpy()
            mean = points["mean_attention_weight"].to_numpy()
            sd = points["attention_weight_seed_sd"].fillna(0).to_numpy()
            axis.plot(x, mean, linestyle=style, color=color, linewidth=2, label=label)
            axis.fill_between(x, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.16)
        axis.axhline(1 / bins, color="#606975", linewidth=1, linestyle=":", label="Uniform weight")
        axis.set_title(f"{gap}-day warning gap", loc="left", fontsize=11, fontweight="bold")
        axis.set_xticks([1, 4, 7, 10, bins])
        axis.set_xlim(1, bins)
        axis.set_ylim(0, 1.06 * upper)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e5eb", linewidth=0.8)
    for axis in axes[len(gaps) :]:
        axis.set_visible(False)
    figure.supxlabel("Observation bin (oldest to newest)", y=0.105, fontsize=11)
    figure.supylabel("Mean attention weight", x=0.023, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    figure.savefig(path, dpi=240)


def write_attention_analysis(
    protocol: PrimaryProtocol,
    output: Path,
    lock: Path,
    reports: Path,
    *,
    device: str = "auto",
) -> tuple[Path, Path, Path]:
    """Audit the frozen results, replay every attention fit, and publish only aggregates."""
    audit_primary_test(protocol, output, lock)
    runs = [
        run for run in read_frozen_runs(protocol, output, lock) if run.model == "attention_lstm"
    ]
    expected = {(gap, seed) for gap in protocol.gaps for seed in protocol.seeds}
    if len(runs) != len(expected) or {(r.gap, r.fitted_seed) for r in runs} != expected:
        raise ValueError(
            "Attention analysis requires the frozen fit for every primary gap and seed."
        )
    inputs = ModelInputs(protocol.data_config, weekly_variant=protocol.weekly_variant)
    batches = {gap: inputs.select("test", gap) for gap in protocol.gaps}

    # 1. Verify each attention replay against the saved held-out probabilities and sample order.
    profiles = []
    readout = []
    for run in runs:
        batch = batches[run.gap]
        saved = pd.read_parquet(output / "test" / run.test_prediction_path)
        columns = list(PREDICTION_COLUMNS[:-1])
        pd.testing.assert_frame_equal(saved[columns], batch.metadata[columns])
        replay = replay_attention(run, batch, device=device)
        np.testing.assert_allclose(replay.probabilities, saved["Probability"], rtol=1e-6, atol=1e-7)
        if replay.weights.shape != batch.weekly.shape[:2] or (replay.weights < 0).any():
            raise ValueError("Expected one nonnegative attention weight for every observation bin.")
        np.testing.assert_allclose(replay.weights.sum(axis=1), 1, rtol=0, atol=1e-6)
        if not np.isfinite(replay.absolute_logit_changes).all():
            raise ValueError("All readout changes must be finite.")
        profiles.append(_weight_profile(replay.weights, batch, run.gap))
        readout.append(_readout_summary(replay, run.gap))

    # 2. Give each physical seed equal weight and retain the sample count per fit.
    profile_keys = [
        "warning_gap_days",
        "outcome",
        "observation_bin",
        "start_day_relative_to_warning",
        "end_day_relative_to_warning",
        "samples_per_fit",
    ]
    profile = (
        pd.concat(profiles, ignore_index=True)
        .groupby(profile_keys, as_index=False)["mean_attention_weight"]
        .agg(mean_attention_weight="mean", attention_weight_seed_sd="std", fitted_runs="size")
    )
    readout_by_gap = pd.DataFrame(readout).groupby("warning_gap_days")
    changes = readout_by_gap.mean()
    changes["test_samples_per_fit"] = changes["test_samples_per_fit"].astype(int)
    changes["paired_logit_change_difference_seed_sd"] = readout_by_gap[
        "paired_mean_logit_change_difference"
    ].std()
    changes["fitted_runs"] = readout_by_gap.size()

    # 3. Render and stage the complete report before updating its public files.
    reports.mkdir(parents=True, exist_ok=True)
    destinations = (
        reports / "tables" / PROFILE_TABLE,
        reports / "tables" / ABLATION_TABLE,
        reports / "figures" / PROFILE_FIGURE,
    )
    with TemporaryDirectory(prefix=".attention-analysis-", dir=reports) as temporary:
        staged = [Path(temporary) / path.name for path in destinations]
        profile.to_csv(staged[0], index=False, float_format="%.8f")
        changes.to_csv(staged[1], float_format="%.8f")
        plot_attention_profiles(profile, staged[2])
        for file, destination in zip(staged, destinations, strict=True):
            destination.parent.mkdir(parents=True, exist_ok=True)
            file.replace(destination)
    return destinations
