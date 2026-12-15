"""Build aggregate tables and figures from the audited primary test results."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from retail_churn.evaluation.primary_test_audit import audit_primary_test
from retail_churn.training.primary_protocol import PrimaryProtocol

AVERAGE_PRECISION = "average_precision"
SUPPORTING_METRICS = (
    "roc_auc",
    "brier_score",
    "precision",
    "recall",
    "f1",
    "recall_at_5_percent",
    "recall_at_10_percent",
)
AVERAGE_PRECISION_TABLE = "primary_test_average_precision.csv"
SUPPORTING_METRICS_TABLE = "primary_test_supporting_metrics.csv"
AVERAGE_PRECISION_FIGURE = "primary_test_ap_by_gap.png"

MODEL_STYLES = {
    "logistic_regression": ("Logistic Regression", "#303946", "o", "--"),
    "xgboost": ("XGBoost", "#697586", "s", ":"),
    "lstm": ("LSTM", "#006DA8", "^", "-"),
    "gru": ("GRU", "#087F62", "v", "-"),
    "cnn_lstm": ("CNN-LSTM", "#844792", "D", "-"),
    "attention_lstm": ("Attention-LSTM", "#BC451F", "P", "-"),
}


def summarize_average_precision(scores: pd.DataFrame) -> pd.DataFrame:
    """Rank mean AP and pair changes from gap zero by model and fitted seed."""
    group_keys = ["model", "warning_gap_days"]
    pair_keys = ["model", "fitted_seed"]

    # 1. Use one observation per fit so the deterministic aliases do not add seed variation.
    fits = scores.drop_duplicates([*group_keys, "fitted_seed"])
    ap = fits.groupby(group_keys, sort=False)[AVERAGE_PRECISION].agg(
        mean_ap="mean", seed_sd="std", fitted_runs="size"
    )

    # 2. Pair changes from gap zero by fitted seed, then compare against both tabular means.
    zero_gap = fits.loc[fits["warning_gap_days"].eq(0), [*pair_keys, AVERAGE_PRECISION]]
    zero_gap = zero_gap.rename(columns={AVERAGE_PRECISION: "gap_zero_ap"})
    paired = fits.merge(zero_gap, on=pair_keys, validate="many_to_one")
    if len(paired) != len(fits):
        raise ValueError("Every reported fit must have a matching gap-zero fit.")
    paired["change"] = paired[AVERAGE_PRECISION] - paired["gap_zero_ap"]
    changes = paired.groupby(group_keys, sort=False)["change"].agg(
        mean_change_vs_gap_zero="mean", change_seed_sd="std"
    )
    ap = ap.join(changes).reset_index()
    ap["ap_rank"] = (
        ap.groupby("warning_gap_days")["mean_ap"].rank(method="min", ascending=False).astype(int)
    )
    baselines = ap.pivot(index="warning_gap_days", columns="model", values="mean_ap")
    for baseline in ("logistic_regression", "xgboost"):
        ap[f"ap_difference_vs_{baseline}"] = ap["mean_ap"] - ap["warning_gap_days"].map(
            baselines[baseline]
        )
    return ap.sort_values(["warning_gap_days", "ap_rank", "model"], ignore_index=True)


def summarize_primary_metrics(scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Report average precision and supporting metrics for the primary comparison."""
    ap = summarize_average_precision(scores)
    group_keys = ["model", "warning_gap_days"]
    fits = scores.drop_duplicates([*group_keys, "fitted_seed"])
    long_scores = fits.melt(id_vars=group_keys, value_vars=SUPPORTING_METRICS, var_name="metric")
    supporting = (
        long_scores.groupby([*group_keys, "metric"], sort=False)["value"]
        .agg(mean="mean", seed_sd="std", fitted_runs="size")
        .reset_index()
        .sort_values(["warning_gap_days", "model", "metric"], ignore_index=True)
    )
    return ap, supporting


def plot_primary_average_precision(ap: pd.DataFrame, positive_rate: float, path: Path) -> None:
    """Plot absolute AP and paired changes with one sample SD across fitted seeds."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    figure = Figure(figsize=(10.8, 5.3), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.105, right=0.97, bottom=0.29, top=0.82, wspace=0.32)
    figure.suptitle(
        "Held-out average precision across warning gaps",
        x=0.105,
        y=0.95,
        ha="left",
        fontsize=17,
        fontweight="bold",
        color="#202A38",
    )
    figure.text(
        0.105,
        0.884,
        f"Test positive rate {positive_rate:.1%} at every gap",
        fontsize=10,
        color="#4B5868",
    )

    panels = (
        (axes[0], "mean_ap", "seed_sd", 1, "Test average precision"),
        (axes[1], "mean_change_vs_gap_zero", "change_seed_sd", 100, "AP change vs. 0 days (pp)"),
    )
    gaps = sorted(ap["warning_gap_days"].unique())
    for axis, column, sd_column, factor, label in panels:
        axis.set_xlabel("Warning gap (days)", fontsize=10)
        axis.set_ylabel(label, fontsize=10)
        axis.set_xticks(gaps)
        axis.set_xlim(gaps[0] - 1.4, gaps[-1] + 1.4)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#DDE4ED", linewidth=0.8)
        axis.tick_params(colors="#394657", labelsize=9)
        for name in ("top", "right", "left"):
            axis.spines[name].set_visible(False)
        axis.spines["bottom"].set_color("#BCC7D5")

        for model, (model_name, color, marker, line) in MODEL_STYLES.items():
            points = ap.loc[ap["model"].eq(model)].sort_values("warning_gap_days")
            axis.plot(
                points["warning_gap_days"],
                points[column] * factor,
                label=model_name,
                color=color,
                marker=marker,
                linestyle=line,
                markersize=5,
                linewidth=1.65,
                zorder=3,
            )
            spread = points.loc[points[sd_column].notna()]
            if not spread.empty:
                axis.errorbar(
                    spread["warning_gap_days"],
                    spread[column] * factor,
                    yerr=spread[sd_column] * factor,
                    fmt="none",
                    ecolor=color,
                    alpha=0.48,
                    capsize=2.5,
                    elinewidth=1.0,
                    zorder=2,
                )

    axes[0].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[1].axhline(0, linestyle="--", color="#8996A6", linewidth=0.9, zorder=1)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.081),
        frameon=False,
        ncols=3,
        fontsize=9,
        labelcolor="#303946",
        handlelength=2.4,
        columnspacing=2.8,
    )
    figure.text(
        0.105,
        0.035,
        "Whiskers show ±1 sample SD across fitted seeds. Logistic Regression uses one deterministic fit per gap.",
        fontsize=9,
        color="#4B5868",
    )
    figure.savefig(path, dpi=280, facecolor="white")


def write_primary_results(
    protocol: PrimaryProtocol, output_root: Path, lock_file: Path, reports_root: Path
) -> tuple[Path, Path, Path]:
    """Verify the source test results and publish aggregate tables and the AP figure."""
    audit_primary_test(protocol, output_root, lock_file)
    test_dir = output_root / "test"
    scores = pd.read_csv(test_dir / "test_metrics.csv", float_precision="round_trip")
    labels = pd.read_parquet(test_dir / scores.iloc[0]["prediction_file"], columns=["Label"])
    ap, supporting = summarize_primary_metrics(scores)
    ap["test_rows"] = len(labels)
    ap["test_positives"] = int(labels["Label"].sum())

    reports_root.mkdir(parents=True, exist_ok=True)
    destinations = (
        reports_root / "tables" / AVERAGE_PRECISION_TABLE,
        reports_root / "tables" / SUPPORTING_METRICS_TABLE,
        reports_root / "figures" / AVERAGE_PRECISION_FIGURE,
    )
    # Prepare all generated files before replacing the public aggregates.
    with TemporaryDirectory(prefix=".primary-results-", dir=reports_root) as temporary_dir:
        staged = [Path(temporary_dir) / path.name for path in destinations]
        ap.to_csv(staged[0], index=False, float_format="%.8f")
        supporting.to_csv(staged[1], index=False, float_format="%.8f")
        plot_primary_average_precision(ap, float(labels["Label"].mean()), staged[2])
        for source, destination in zip(staged, destinations, strict=True):
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)

    return destinations
