"""Audit the calibration of saved primary test probabilities."""

from __future__ import annotations

from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from retail_churn.evaluation.primary_results import MODEL_STYLES
from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import PrimaryProtocol

CALIBRATION_TABLE = "primary_test_calibration.csv"
CALIBRATION_BINS = "primary_test_calibration_bins.csv"
RELIABILITY_FIGURE = "primary_test_reliability.png"
BIN_EDGES = np.arange(11, dtype=np.float64) / 10
MODEL_GAP = ["model", "warning_gap_days"]


def score_calibration(
    labels: np.ndarray, probabilities: np.ndarray
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Return Brier score, fixed-width ECE, and the ten bins for a single fitted model."""
    if labels.ndim != 1 or probabilities.shape != labels.shape or not len(labels):
        raise ValueError("Calibration requires aligned and nonempty vectors of labels and scores.")
    if (
        not np.isin(labels, [0, 1]).all()
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")

    # Interior boundary values enter the higher bin. Both zero and one remain in range.
    indices = np.searchsorted(BIN_EDGES[1:-1], probabilities, side="right")
    bin_count = len(BIN_EDGES) - 1
    counts = np.bincount(indices, minlength=bin_count)
    positives = np.bincount(indices, weights=labels, minlength=bin_count).astype(np.int64)
    probability_sums = np.bincount(indices, weights=probabilities, minlength=bin_count)
    occupied = counts > 0
    observed = np.divide(positives, counts, out=np.full(bin_count, np.nan), where=occupied)
    predicted = np.divide(probability_sums, counts, out=np.full(bin_count, np.nan), where=occupied)
    difference = predicted - observed
    bins = pd.DataFrame(
        {
            "bin_index": np.arange(bin_count),
            "lower_probability": BIN_EDGES[:-1],
            "upper_probability": BIN_EDGES[1:],
            "sample_count": counts,
            "positive_count": positives,
            "mean_probability": predicted,
            "observed_positive_rate": observed,
            "probability_minus_observed": difference,
        }
    )
    test_rows = len(labels)
    if counts.sum() != test_rows or positives.sum() != labels.sum():
        raise ValueError("The probability bins must account for every test row and positive label.")
    prevalence = float(labels.mean())
    mean_probability = float(probabilities.mean())
    metrics = {
        "test_rows_per_fit": test_rows,
        "positives_per_fit": int(labels.sum()),
        "positive_rate": prevalence,
        "brier_score": float(np.mean(np.square(probabilities - labels))),
        "ece": float(np.dot(counts[occupied] / test_rows, np.abs(difference[occupied]))),
        "mean_probability": mean_probability,
        "mean_probability_minus_prevalence": mean_probability - prevalence,
    }
    return metrics, bins


def plot_reliability(bins: pd.DataFrame, path: Path) -> None:
    """Compare observed and predicted inactivity at each gap with a shared probability scale."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    # Average rates over nonempty fits in each bin, while retaining the mean bin size over all fits.
    series = bins.groupby([*MODEL_GAP, "bin_index"], as_index=False).agg(
        predicted=("mean_probability", "mean"),
        observed=("observed_positive_rate", "mean"),
        mean_count=("sample_count", "mean"),
    )
    gaps = sorted(series["warning_gap_days"].unique())
    available_models = set(series["model"])
    styles = {name: style for name, style in MODEL_STYLES.items() if name in available_models}
    largest_bin = series["mean_count"].max()
    figure = Figure(figsize=(9.5, 9.2), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots((len(gaps) + 1) // 2, 2, sharex=True, sharey=True, squeeze=False).ravel()
    figure.subplots_adjust(left=0.11, right=0.97, bottom=0.17, top=0.855, hspace=0.27, wspace=0.14)
    figure.suptitle(
        "Calibration of held-out inactivity probabilities",
        x=0.11,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.text(
        0.11,
        0.91,
        "Primary 60-day target · larger markers indicate more test rows per fit",
        fontsize=9.5,
    )

    for axis, gap in zip(axes, gaps, strict=False):
        axis.plot([0, 1], [0, 1], color="#7a838e", linestyle=":", linewidth=1.3)
        at_gap = series.loc[series["warning_gap_days"].eq(gap)]
        for model, (_, color, marker, linestyle) in styles.items():
            points = at_gap.loc[at_gap["model"].eq(model)].sort_values("bin_index")
            axis.plot(
                points["predicted"],
                points["observed"],
                color=color,
                linestyle=linestyle,
                linewidth=1.35,
                alpha=0.8,
            )
            present = points.loc[points["predicted"].notna()]
            axis.scatter(
                present["predicted"],
                present["observed"],
                s=11 + 39 * present["mean_count"] / largest_bin,
                color=color,
                marker=marker,
                clip_on=False,
                zorder=3,
            )
        axis.set_title(f"{gap}-day warning gap", loc="left", fontsize=11, fontweight="bold")
        axis.set_aspect("equal", adjustable="box")
        axis.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(6) / 5, yticks=np.arange(6) / 5)
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        axis.spines[["right", "top"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#e1e5eb", linewidth=0.75)
    for axis in axes[len(gaps) :]:
        axis.set_visible(False)

    figure.supxlabel("Mean predicted probability", y=0.105, fontsize=11)
    figure.supylabel("Observed positive rate", x=0.025, fontsize=11)
    handles = [
        Line2D([], [], label=label, color=color, marker=marker, linestyle=style, markersize=4)
        for label, color, marker, style in styles.values()
    ]
    handles.append(Line2D([], [], label="Perfect calibration", color="#7a838e", linestyle=":"))
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    figure.savefig(path, dpi=240)


def write_calibration_analysis(
    protocol: PrimaryProtocol, output: Path, lock: Path, reports: Path
) -> tuple[Path, Path, Path]:
    """Audit saved predictions and publish fit-level bins, summary metrics, and the figure."""
    audit = audit_primary_test(protocol, output, lock)
    test = output / "test"
    scores = pd.read_csv(test / "test_metrics.csv", float_precision="round_trip")
    # Count each physical fit once. The deterministic Logistic aliases share one file.
    fits = scores.drop_duplicates([*MODEL_GAP, "fitted_seed"])
    if len(fits) != audit.prediction_files or not fits["prediction_file"].is_unique:
        raise ValueError("Expected one unique prediction file per physical calibration fit.")

    per_fit = []
    all_bins = []
    for fit in fits.itertuples(index=False):
        predictions = pd.read_parquet(test / fit.prediction_file, columns=["Label", "Probability"])
        metrics, bins = score_calibration(
            predictions["Label"].to_numpy(), predictions["Probability"].to_numpy(dtype=np.float64)
        )
        if not isclose(metrics["brier_score"], fit.brier_score, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"The Brier score did not replay for {fit.prediction_file}.")
        keys = {
            "model": fit.model,
            "warning_gap_days": fit.warning_gap_days,
            "fitted_seed": fit.fitted_seed,
        }
        per_fit.append(keys | metrics)
        all_bins.append(bins.assign(**keys))

    summary = (
        pd.DataFrame(per_fit)
        .groupby(MODEL_GAP, as_index=False)
        .agg(
            fitted_runs=("fitted_seed", "size"),
            test_rows_per_fit=("test_rows_per_fit", "first"),
            positives_per_fit=("positives_per_fit", "first"),
            positive_rate=("positive_rate", "first"),
            mean_brier_score=("brier_score", "mean"),
            brier_score_seed_sd=("brier_score", "std"),
            mean_ece=("ece", "mean"),
            ece_seed_sd=("ece", "std"),
            mean_probability=("mean_probability", "mean"),
            mean_probability_minus_prevalence=("mean_probability_minus_prevalence", "mean"),
        )
        .sort_values(["warning_gap_days", "model"], ignore_index=True)
    )
    bins = pd.concat(all_bins, ignore_index=True)
    identity = [*MODEL_GAP, "fitted_seed"]
    bin_columns = [*identity, *[column for column in bins if column not in identity]]
    bins = bins[bin_columns].sort_values(
        ["warning_gap_days", "model", "fitted_seed", "bin_index"], ignore_index=True
    )

    # Stage all three outputs before replacing files used by the README and analysis notes.
    reports.mkdir(parents=True, exist_ok=True)
    destinations = (
        reports / "tables" / CALIBRATION_TABLE,
        reports / "tables" / CALIBRATION_BINS,
        reports / "figures" / RELIABILITY_FIGURE,
    )
    with TemporaryDirectory(prefix=".calibration-analysis-", dir=reports) as temporary:
        staged = [Path(temporary) / path.name for path in destinations]
        summary.to_csv(staged[0], index=False, float_format="%.8f")
        bins.to_csv(staged[1], index=False, float_format="%.8f")
        plot_reliability(bins, staged[2])
        for file, destination in zip(staged, destinations, strict=True):
            destination.parent.mkdir(parents=True, exist_ok=True)
            file.replace(destination)
    return destinations
